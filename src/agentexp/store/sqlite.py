"""Embedded default backend: one SQLite file, FTS5 for lexical search, exact cosine search
over key vectors with numpy. Needs no external service."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from agentexp.model import (
    CheckLevel,
    CriterionScore,
    ExperienceUnit,
    Form,
    HistoryRecord,
    Origin,
    Project,
    Relation,
    RelationType,
    Review,
    Session,
    Status,
    Trajectory,
    UsageEvent,
    utcnow,
)
from agentexp.store.base import Direction, IndexKey, KeyKind
from agentexp.text import content_words, segmenter_name

SCHEMA_VERSION = "6"

def recorded_embedder(path: str | Path) -> str | None:
    """The embedder a library file was indexed with (its ``embedder`` meta), read without
    creating, migrating, or writing the file; ``None`` for ``:memory:``, a file that does not
    exist yet, or one that records none."""
    if str(path) == ":memory:":
        return None
    file = Path(path).expanduser()
    if not file.is_file():
        return None
    try:
        conn = sqlite3.connect(f"{file.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error:
        return None
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = 'embedder'").fetchone()
    except sqlite3.Error:  # not a library file: no meta table
        return None
    finally:
        conn.close()
    return row[0] if row else None


_RUBRIC_1 = {"faithfulness": "evidential_support"}
"""Criteria renamed when the review rubric was aligned with the survey's §7.2 questions."""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS units (
    id TEXT PRIMARY KEY, status TEXT, form TEXT, origin TEXT, version INTEGER, data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trajectories (id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS relations (
    id TEXT PRIMARY KEY, type TEXT, src TEXT, dst TEXT, data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS relations_src ON relations (src, type);
CREATE INDEX IF NOT EXISTS relations_dst ON relations (dst, type);
CREATE TABLE IF NOT EXISTS history (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, unit_id TEXT, version INTEGER, data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS history_unit ON history (unit_id, seq);
CREATE TABLE IF NOT EXISTS keys (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, unit_id TEXT, kind TEXT, text TEXT, vector BLOB
);
CREATE INDEX IF NOT EXISTS keys_unit ON keys (unit_id);
CREATE VIRTUAL TABLE IF NOT EXISTS keys_fts USING fts5 (text, unit_id UNINDEXED, kind UNINDEXED);
CREATE TABLE IF NOT EXISTS usage (id TEXT PRIMARY KEY, episode_id TEXT, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS usage_units (
    usage_id TEXT, unit_id TEXT, PRIMARY KEY (usage_id, unit_id)
);
CREATE INDEX IF NOT EXISTS usage_units_unit ON usage_units (unit_id);
CREATE TABLE IF NOT EXISTS reviews (id TEXT PRIMARY KEY, unit_id TEXT, data TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS reviews_unit ON reviews (unit_id);
CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, project TEXT, updated_at TEXT, data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_project ON sessions (project, updated_at);
"""


class SQLiteGraphStore:
    """``SQLiteGraphStore("exp.db")`` for a file, ``SQLiteGraphStore(":memory:")`` for tests."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._depth = 0
        self.mechanism_id: str | None = None
        self._vector_cache: tuple[list[str], list[str], np.ndarray] | None = None
        self._vector_data_version: int | None = None
        self._conn.executescript(_SCHEMA)
        self._ensure_usage_episode_index()
        self._conn.execute(
            "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
            (SCHEMA_VERSION,),
        )
        version = self.get_meta("schema_version")
        if version != SCHEMA_VERSION:
            self._migrate(version)
        seg = segmenter_name()
        if self.get_meta("fts_segmenter") != seg:
            with self.transaction():
                has_keys = self._conn.execute("SELECT 1 FROM keys LIMIT 1").fetchone() is not None
                if has_keys:
                    self._rebuild_fts()
                self.set_meta("fts_segmenter", seg)

    def _ensure_usage_episode_index(self) -> None:
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(usage)").fetchall()}
        if "episode_id" not in cols:
            self._conn.execute("ALTER TABLE usage ADD COLUMN episode_id TEXT")
            self._conn.execute(
                "UPDATE usage SET episode_id = json_extract(data, '$.episode_id') "
                "WHERE episode_id IS NULL"
            )
        self._conn.execute("CREATE INDEX IF NOT EXISTS usage_episode ON usage (episode_id)")

    def _migrate(self, version: str | None) -> None:
        """Version 2 stores index keys in FTS5 as word-segmented text (see ``agentexp.text``);
        earlier libraries are re-tokenized from their stored key text. Version 3 keeps reviews
        as their own records; a review stored inside a unit moves to the ``reviews`` table.
        Version 4 adds projects and sessions; their tables are created with the schema, and
        units and trajectories stored before it have no project (general). Version 5 indexes
        ``usage.episode_id`` and removes stale index keys left on retired or rejected units.
        Version 6 adds ``kind`` to ``keys_fts`` for field-weighted lexical search."""
        before = int(version) if version and version.isdigit() else 1
        with self.transaction():
            if before < 3:
                self._move_inline_reviews()
            if before < 5:
                self._conn.execute(
                    "DELETE FROM keys WHERE unit_id IN "
                    "(SELECT id FROM units WHERE status IN ('retired', 'rejected'))"
                )
                self._vector_cache = None
            if before < 6:
                self._rebuild_fts()
            self.set_meta("schema_version", SCHEMA_VERSION)

    def _rebuild_fts(self) -> None:
        self._conn.execute("DROP TABLE IF EXISTS keys_fts")
        self._conn.execute(
            "CREATE VIRTUAL TABLE keys_fts USING fts5 (text, unit_id UNINDEXED, kind UNINDEXED)"
        )
        rows = self._conn.execute("SELECT unit_id, kind, text FROM keys ORDER BY seq").fetchall()
        for unit_id, kind, text in rows:
            self._conn.execute(
                "INSERT INTO keys_fts (text, unit_id, kind) VALUES (?, ?, ?)",
                (" ".join(content_words(text)), unit_id, kind),
            )

    def _move_inline_reviews(self) -> None:
        for (raw,) in self._conn.execute("SELECT data FROM units").fetchall():
            data = json.loads(raw)
            inline = data.get("review")
            if not inline:
                continue
            unit = ExperienceUnit.model_validate(data)
            criteria = [
                CriterionScore.model_validate(
                    {**c, "criterion": _RUBRIC_1.get(c["criterion"], c["criterion"])}
                )
                for c in inline.get("criteria", [])
            ]
            self.put_review(
                Review(
                    unit_id=unit.id,
                    unit_version=unit.version,
                    content_hash=unit.content_hash(),
                    rubric=1,
                    score=inline["score"],
                    criteria=criteria,
                    feedback=inline.get("feedback", ""),
                    reviewer=inline.get("reviewer"),
                    reviewed_at=inline.get("reviewed_at") or unit.updated_at,
                )
            )
            self._conn.execute(
                "UPDATE units SET data = ? WHERE id = ?", (unit.model_dump_json(), unit.id)
            )

    def clone(self, path: str | Path = ":memory:") -> SQLiteGraphStore:
        """An independent copy of the whole store, for an evaluation condition or a trial that
        must not touch this one."""
        with self._lock:
            if self._depth:
                raise RuntimeError("cannot clone inside a transaction")
            copy = SQLiteGraphStore(path)
            self._conn.backup(copy._conn)
            copy._vector_cache = None
            copy._vector_data_version = None
            return copy

    # --- transactions ---------------------------------------------------------------------

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Nestable and thread-safe. The outermost level runs ``BEGIN IMMEDIATE`` and commits;
        a nested level is a savepoint, so an error inside it discards only that level's
        changes before propagating."""
        with self._lock:
            depth = self._depth
            savepoint = f"sp_{depth}"
            self._conn.execute("BEGIN IMMEDIATE" if depth == 0 else f"SAVEPOINT {savepoint}")
            self._depth += 1
            try:
                yield
            except BaseException:
                self._depth = depth
                if depth == 0:
                    self._conn.execute("ROLLBACK")
                else:
                    self._conn.execute(f"ROLLBACK TO {savepoint}")
                    self._conn.execute(f"RELEASE {savepoint}")
                self._vector_cache = None
                self._vector_data_version = None
                raise
            else:
                self._depth = depth
                self._conn.execute("COMMIT" if depth == 0 else f"RELEASE {savepoint}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self.transaction():
            self._conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # --- units ----------------------------------------------------------------------------

    def put_unit(
        self,
        unit: ExperienceUnit,
        *,
        operation: str = "insert",
        check_level: CheckLevel = "none",
        reason: str = "",
    ) -> ExperienceUnit:
        with self.transaction():
            self._conn.execute(
                """INSERT INTO units (id, status, form, origin, version, data)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT (id) DO UPDATE SET status = excluded.status,
                     form = excluded.form, origin = excluded.origin,
                     version = excluded.version, data = excluded.data""",
                (
                    unit.id,
                    unit.status,
                    unit.form,
                    unit.origin,
                    unit.version,
                    unit.model_dump_json(),
                ),
            )
            record = HistoryRecord(
                unit_id=unit.id,
                version=unit.version,
                operation=operation,
                check_level=check_level,
                reason=reason,
                snapshot=unit.model_dump(mode="json"),
                mechanism_id=self.mechanism_id,
            )
            self._conn.execute(
                "INSERT INTO history (unit_id, version, data) VALUES (?, ?, ?)",
                (unit.id, unit.version, record.model_dump_json()),
            )
        return unit

    def update_unit(
        self,
        unit: ExperienceUnit,
        *,
        operation: str,
        check_level: CheckLevel = "none",
        reason: str = "",
    ) -> ExperienceUnit:
        current = self.get_unit(unit.id)
        version = (current.version if current else unit.version - 1) + 1
        updated = unit.model_copy(update={"version": version, "updated_at": utcnow()})
        return self.put_unit(updated, operation=operation, check_level=check_level, reason=reason)

    def get_unit(self, unit_id: str) -> ExperienceUnit | None:
        with self._lock:
            row = self._conn.execute("SELECT data FROM units WHERE id = ?", (unit_id,)).fetchone()
            return ExperienceUnit.model_validate_json(row[0]) if row else None

    def list_units(
        self,
        *,
        status: Status | Sequence[Status] | None = None,
        form: Form | None = None,
        origin: Origin | None = None,
    ) -> list[ExperienceUnit]:
        clauses, params = [], []
        if status is not None:
            statuses = [status] if isinstance(status, str) else list(status)
            clauses.append(f"status IN ({','.join('?' * len(statuses))})")
            params.extend(statuses)
        if form is not None:
            clauses.append("form = ?")
            params.append(form)
        if origin is not None:
            clauses.append("origin = ?")
            params.append(origin)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT data FROM units {where} ORDER BY rowid", params
            ).fetchall()
        return [ExperienceUnit.model_validate_json(r[0]) for r in rows]

    def history(self, unit_id: str) -> list[HistoryRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT data FROM history WHERE unit_id = ? ORDER BY seq", (unit_id,)
            ).fetchall()
        return [HistoryRecord.model_validate_json(r[0]) for r in rows]

    def purge_unit(self, unit_id: str, reason: str) -> HistoryRecord:
        """Erase a unit: its content, history snapshots, index keys, relations, reviews, and the
        text adapted from it in usage events. One tombstone history record remains."""
        unit = self.get_unit(unit_id)
        if unit is None:
            raise KeyError(f"no unit {unit_id}")
        last = max([h.version for h in self.history(unit_id)] + [unit.version])
        tombstone = HistoryRecord(
            unit_id=unit_id,
            version=last + 1,
            operation="purge",
            reason=reason,
            snapshot={},
            mechanism_id=self.mechanism_id,
        )
        with self.transaction():
            for event in self.usage_for(unit_id):

                def without(texts: dict[str, str]) -> dict[str, str]:
                    return {k: v for k, v in texts.items() if k != unit_id}

                revisions = [
                    r.model_copy(update={"supplied_text": without(r.supplied_text)})
                    for r in event.revisions
                ]
                erased = event.model_copy(
                    update={"supplied_text": without(event.supplied_text), "revisions": revisions}
                )
                if erased != event:
                    self.put_usage(erased)
            self._conn.execute("DELETE FROM units WHERE id = ?", (unit_id,))
            self._conn.execute("DELETE FROM history WHERE unit_id = ?", (unit_id,))
            self._conn.execute("DELETE FROM keys WHERE unit_id = ?", (unit_id,))
            self._conn.execute("DELETE FROM keys_fts WHERE unit_id = ?", (unit_id,))
            self._conn.execute("DELETE FROM relations WHERE src = ? OR dst = ?", (unit_id, unit_id))
            self._conn.execute("DELETE FROM reviews WHERE unit_id = ?", (unit_id,))
            self._conn.execute(
                "INSERT INTO history (unit_id, version, data) VALUES (?, ?, ?)",
                (unit_id, tombstone.version, tombstone.model_dump_json()),
            )
            self._vector_cache = None
        return tombstone

    # --- trajectories ---------------------------------------------------------------------

    def put_trajectory(self, trajectory: Trajectory) -> None:
        with self.transaction():
            self._conn.execute(
                """INSERT INTO trajectories (id, data) VALUES (?, ?)
                   ON CONFLICT (id) DO UPDATE SET data = excluded.data""",
                (trajectory.id, trajectory.model_dump_json()),
            )

    def get_trajectory(self, trajectory_id: str) -> Trajectory | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM trajectories WHERE id = ?", (trajectory_id,)
            ).fetchone()
        return Trajectory.model_validate_json(row[0]) if row else None

    def list_trajectories(self) -> list[Trajectory]:
        with self._lock:
            rows = self._conn.execute("SELECT data FROM trajectories ORDER BY rowid").fetchall()
        return [Trajectory.model_validate_json(r[0]) for r in rows]

    def recent_trajectories(
        self,
        *,
        limit: int = 20,
        before_id: str | None = None,
        predicate: Callable[[Trajectory], bool] | None = None,
    ) -> list[Trajectory]:
        """Up to ``limit`` most recent trajectories matching ``predicate`` (oldest first),
        scanning newest-first so large stores do not deserialize every historical run."""
        if limit <= 0:
            return []
        matched: list[Trajectory] = []
        with self._lock:
            pos_row = (
                self._conn.execute(
                    "SELECT rowid FROM trajectories WHERE id = ?", (before_id,)
                ).fetchone()
                if before_id is not None
                else None
            )
            if pos_row is not None:
                cursor = self._conn.execute(
                    "SELECT data FROM trajectories WHERE rowid < ? ORDER BY rowid DESC",
                    (pos_row[0],),
                )
            else:
                cursor = self._conn.execute("SELECT data FROM trajectories ORDER BY rowid DESC")
            for (raw,) in cursor:
                traj = Trajectory.model_validate_json(raw)
                if predicate is None or predicate(traj):
                    matched.append(traj)
                    if len(matched) >= limit:
                        break
        matched.reverse()
        return matched

    # --- relations ------------------------------------------------------------------------

    def add_relation(self, relation: Relation) -> None:
        with self.transaction():
            self._conn.execute(
                """INSERT INTO relations (id, type, src, dst, data) VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT (id) DO UPDATE SET data = excluded.data""",
                (
                    relation.id,
                    relation.type,
                    relation.src,
                    relation.dst,
                    relation.model_dump_json(),
                ),
            )

    def remove_relation(self, relation_id: str) -> None:
        with self.transaction():
            self._conn.execute("DELETE FROM relations WHERE id = ?", (relation_id,))

    def relations(
        self,
        node_id: str,
        *,
        types: Sequence[RelationType] | None = None,
        direction: Direction = "out",
    ) -> list[Relation]:
        ends = {"out": ["src"], "in": ["dst"], "both": ["src", "dst"]}[direction]
        where = " OR ".join(f"{end} = ?" for end in ends)
        params: list[str] = [node_id] * len(ends)
        sql = f"SELECT data FROM relations WHERE ({where})"
        if types:
            sql += f" AND type IN ({','.join('?' * len(types))})"
            params.extend(types)
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY rowid", params).fetchall()
        return [Relation.model_validate_json(r[0]) for r in rows]

    # --- index keys -----------------------------------------------------------------------

    def put_keys(self, unit_id: str, keys: Sequence[IndexKey]) -> None:
        with self.transaction():
            self._conn.execute("DELETE FROM keys WHERE unit_id = ?", (unit_id,))
            self._conn.execute("DELETE FROM keys_fts WHERE unit_id = ?", (unit_id,))
            for key in keys:
                blob = (
                    np.asarray(key.vector, dtype=np.float32).tobytes()
                    if key.vector is not None
                    else None
                )
                self._conn.execute(
                    "INSERT INTO keys (unit_id, kind, text, vector) VALUES (?, ?, ?, ?)",
                    (unit_id, key.kind, key.text, blob),
                )
                self._conn.execute(
                    "INSERT INTO keys_fts (text, unit_id, kind) VALUES (?, ?, ?)",
                    (" ".join(content_words(key.text)), unit_id, key.kind),
                )
            self._vector_cache = None
            self._vector_data_version = None

    def delete_keys(self, unit_id: str) -> None:
        with self.transaction():
            self._conn.execute("DELETE FROM keys WHERE unit_id = ?", (unit_id,))
            self._conn.execute("DELETE FROM keys_fts WHERE unit_id = ?", (unit_id,))
            self._vector_cache = None
            self._vector_data_version = None

    def keys(self, unit_id: str) -> list[IndexKey]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT kind, text, vector FROM keys WHERE unit_id = ? ORDER BY seq", (unit_id,)
            ).fetchall()
        return [
            IndexKey(
                kind=kind,
                text=text,
                vector=np.frombuffer(blob, dtype=np.float32).tolist() if blob else None,
            )
            for kind, text, blob in rows
        ]

    def search_lexical(
        self,
        text: str,
        *,
        limit: int = 20,
        kind_weights: Mapping[KeyKind, float] | None = None,
    ) -> list[tuple[str, float]]:
        tokens = list(dict.fromkeys(content_words(text)))
        if not tokens:
            return []
        query = " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)
        with self._lock:
            rows = self._conn.execute(
                """SELECT unit_id, kind, bm25(keys_fts) FROM keys_fts WHERE keys_fts MATCH ?
                   ORDER BY bm25(keys_fts) LIMIT ?""",
                (query, limit * 8),
            ).fetchall()
        best: dict[str, float] = {}
        for unit_id, kind, score in rows:
            weight = 1.0 if kind_weights is None else float(kind_weights.get(kind, 1.0))
            if weight <= 0:
                continue
            weighted = (-score) * weight
            best[unit_id] = max(best.get(unit_id, float("-inf")), weighted)
        return sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:limit]

    def search_vectors(
        self,
        vector: Sequence[float],
        *,
        limit: int = 20,
        kind_weights: Mapping[KeyKind, float] | None = None,
    ) -> list[tuple[str, float]]:
        with self._lock:
            ids, kinds, matrix = self._vectors()
        query = np.asarray(vector, dtype=np.float32)
        if not ids or matrix.shape[1] != query.shape[0]:
            return []
        norm = np.linalg.norm(query)
        if norm == 0:
            return []
        scores = matrix @ (query / norm)
        best: dict[str, float] = {}
        for unit_id, kind, score in zip(ids, kinds, scores.tolist(), strict=True):
            weight = 1.0 if kind_weights is None else float(kind_weights.get(kind, 1.0))
            if weight <= 0:
                continue
            weighted = score * weight if score > 0 else score
            best[unit_id] = max(best.get(unit_id, float("-inf")), weighted)
        return sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:limit]

    def _vectors(self) -> tuple[list[str], list[str], np.ndarray]:
        data_version = self._conn.execute("PRAGMA data_version").fetchone()[0]
        if self._vector_cache is None or self._vector_data_version != data_version:
            rows = self._conn.execute(
                "SELECT unit_id, kind, vector FROM keys WHERE vector IS NOT NULL ORDER BY seq"
            ).fetchall()
            ids = [r[0] for r in rows]
            kinds = [r[1] for r in rows]
            vecs = [np.frombuffer(r[2], dtype=np.float32) for r in rows]
            dims = {v.shape[0] for v in vecs}
            if len(dims) > 1:  # mixed embedders: keep the most recent dimension only
                dim = vecs[-1].shape[0]
                keep = [i for i, v in enumerate(vecs) if v.shape[0] == dim]
                ids = [ids[i] for i in keep]
                kinds = [kinds[i] for i in keep]
                vecs = [vecs[i] for i in keep]
            if vecs:
                matrix = np.vstack(vecs)
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                matrix = matrix / np.where(norms == 0, 1, norms)
            else:
                matrix = np.zeros((0, 0), dtype=np.float32)
            self._vector_cache = (ids, kinds, matrix)
            self._vector_data_version = data_version
        return self._vector_cache

    # --- reviews --------------------------------------------------------------------------

    def put_review(self, review: Review) -> None:
        with self.transaction():
            self._conn.execute(
                """INSERT INTO reviews (id, unit_id, data) VALUES (?, ?, ?)
                   ON CONFLICT (id) DO NOTHING""",
                (review.id, review.unit_id, review.model_dump_json()),
            )

    def reviews(self, unit_id: str | None = None) -> list[Review]:
        with self._lock:
            if unit_id is None:
                rows = self._conn.execute("SELECT data FROM reviews ORDER BY rowid").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT data FROM reviews WHERE unit_id = ? ORDER BY rowid", (unit_id,)
                ).fetchall()
        return [Review.model_validate_json(r[0]) for r in rows]

    # --- usage ----------------------------------------------------------------------------

    def put_usage(self, event: UsageEvent) -> None:
        unit_ids = set(event.retrieved) | set(event.selected) | set(event.supplied)
        unit_ids |= set(event.applied or [])
        with self.transaction():
            self._conn.execute(
                """INSERT INTO usage (id, episode_id, data) VALUES (?, ?, ?)
                   ON CONFLICT (id) DO UPDATE SET episode_id = excluded.episode_id,
                   data = excluded.data""",
                (event.id, event.episode_id, event.model_dump_json()),
            )
            self._conn.executemany(
                "INSERT OR IGNORE INTO usage_units (usage_id, unit_id) VALUES (?, ?)",
                [(event.id, uid) for uid in sorted(unit_ids)],
            )

    def get_usage(self, usage_id: str) -> UsageEvent | None:
        with self._lock:
            row = self._conn.execute("SELECT data FROM usage WHERE id = ?", (usage_id,)).fetchone()
        return UsageEvent.model_validate_json(row[0]) if row else None

    def usage_for(self, unit_id: str) -> list[UsageEvent]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT u.data FROM usage u JOIN usage_units uu ON uu.usage_id = u.id
                   WHERE uu.unit_id = ? ORDER BY u.rowid""",
                (unit_id,),
            ).fetchall()
        return [UsageEvent.model_validate_json(r[0]) for r in rows]

    def usage_for_episode(self, episode_id: str) -> list[UsageEvent]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT data FROM usage WHERE episode_id = ? ORDER BY rowid",
                (episode_id,),
            ).fetchall()
        return [UsageEvent.model_validate_json(r[0]) for r in rows]

    def list_usage(self) -> list[UsageEvent]:
        with self._lock:
            rows = self._conn.execute("SELECT data FROM usage ORDER BY rowid").fetchall()
        return [UsageEvent.model_validate_json(r[0]) for r in rows]

    # --- projects and sessions --------------------------------------------------------------

    def put_project(self, project: Project) -> None:
        with self.transaction():
            self._conn.execute(
                """INSERT INTO projects (id, data) VALUES (?, ?)
                   ON CONFLICT (id) DO UPDATE SET data = excluded.data""",
                (project.id, project.model_dump_json()),
            )

    def get_project(self, project_id: str) -> Project | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
        return Project.model_validate_json(row[0]) if row else None

    def list_projects(self) -> list[Project]:
        with self._lock:
            rows = self._conn.execute("SELECT data FROM projects ORDER BY rowid").fetchall()
        return [Project.model_validate_json(r[0]) for r in rows]

    def delete_project(self, project_id: str) -> None:
        with self.transaction():
            self._conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))

    def put_session(self, session: Session) -> None:
        with self.transaction():
            self._conn.execute(
                """INSERT INTO sessions (id, project, updated_at, data) VALUES (?, ?, ?, ?)
                   ON CONFLICT (id) DO UPDATE SET project = excluded.project,
                   updated_at = excluded.updated_at, data = excluded.data""",
                (
                    session.id,
                    session.project,
                    session.updated_at.isoformat(),
                    session.model_dump_json(),
                ),
            )

    def get_session(self, session_id: str) -> Session | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return Session.model_validate_json(row[0]) if row else None

    def list_sessions(
        self, *, project: str | None = None, unscoped: bool = False
    ) -> list[Session]:
        with self._lock:
            if unscoped:
                rows = self._conn.execute(
                    "SELECT data FROM sessions WHERE project IS NULL ORDER BY updated_at DESC"
                ).fetchall()
            elif project is not None:
                rows = self._conn.execute(
                    "SELECT data FROM sessions WHERE project = ? ORDER BY updated_at DESC",
                    (project,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT data FROM sessions ORDER BY updated_at DESC"
                ).fetchall()
        return [Session.model_validate_json(r[0]) for r in rows]

    def delete_session(self, session_id: str) -> None:
        with self.transaction():
            self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
