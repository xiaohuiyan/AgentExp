"""Embedded default backend: one SQLite file, FTS5 for lexical search, exact cosine search
over key vectors with numpy. Needs no external service."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC
from pathlib import Path
from typing import Any, get_args

import numpy as np

from agentexp.model import (
    CheckLevel,
    CriterionScore,
    DecisionPoint,
    ExperienceUnit,
    Form,
    HistoryRecord,
    IntentProfile,
    Origin,
    Project,
    Relation,
    RelationType,
    Review,
    Session,
    Status,
    Trajectory,
    UsageEvent,
    new_id,
    utcnow,
)
from agentexp.store.base import Direction, IndexKey, KeyKind, TrajectorySummary, UnitFacets
from agentexp.store.independent import MemberIndex
from agentexp.store.vector_cache import Packed, packed_vectors
from agentexp.text import content_words, segmenter_name

SCHEMA_VERSION = "11"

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

_INTENT_HISTORY = """
CREATE TABLE IF NOT EXISTS intent_at_upgrade (
    unit_id TEXT PRIMARY KEY REFERENCES units(id) ON DELETE CASCADE,
    version INTEGER NOT NULL, data TEXT NOT NULL
);
"""

_SCHEMA = _INTENT_HISTORY + """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS units (
    id TEXT PRIMARY KEY, status TEXT, form TEXT, origin TEXT, version INTEGER, data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS units_status_form ON units (status, form);
CREATE TABLE IF NOT EXISTS decision_points (id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS decision_members (
    unit_id TEXT PRIMARY KEY REFERENCES units(id) ON DELETE CASCADE,
    point_id TEXT NOT NULL REFERENCES decision_points(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS members_by_point ON decision_members (point_id, unit_id);
CREATE UNIQUE INDEX IF NOT EXISTS decision_names ON decision_points (
    json_extract(data,'$.goal'), json_extract(data,'$.granularity'),
    json_quote(json_extract(data,'$.project'))
);
CREATE TABLE IF NOT EXISTS experience_intents (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, unit_id TEXT UNIQUE NOT NULL
    REFERENCES units(id) ON DELETE CASCADE, data TEXT NOT NULL, vector BLOB
);
CREATE VIRTUAL TABLE IF NOT EXISTS intent_fts USING fts5(text, unit_id UNINDEXED);
CREATE TRIGGER IF NOT EXISTS remove_intent_posting AFTER DELETE ON experience_intents
BEGIN DELETE FROM intent_fts WHERE rowid=old.seq; END;
CREATE TABLE IF NOT EXISTS decision_changes (
    seq INTEGER PRIMARY KEY, point_id TEXT NOT NULL, unit_id TEXT, operation TEXT NOT NULL,
    data TEXT NOT NULL, changed_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS changes_by_member ON decision_changes(unit_id, operation, seq);
CREATE TABLE IF NOT EXISTS trajectories (id TEXT PRIMARY KEY, data TEXT NOT NULL, tags TEXT);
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
CREATE TABLE IF NOT EXISTS unit_index (
    id TEXT PRIMARY KEY, status TEXT, form TEXT, origin TEXT, title TEXT, types TEXT,
    source TEXT, task_family TEXT, project TEXT, reliability REAL, updated_at TEXT,
    evidence TEXT, precedent TEXT, content_hash TEXT, search TEXT
);
CREATE INDEX IF NOT EXISTS unit_index_updated ON unit_index (updated_at);
CREATE TRIGGER IF NOT EXISTS unit_index_stale_on_insert AFTER INSERT ON units
    BEGIN DELETE FROM unit_index WHERE id = NEW.id; END;
CREATE TRIGGER IF NOT EXISTS unit_index_stale_on_update AFTER UPDATE ON units
    BEGIN DELETE FROM unit_index WHERE id = OLD.id; END;
CREATE TRIGGER IF NOT EXISTS unit_index_stale_on_delete AFTER DELETE ON units
    BEGIN DELETE FROM unit_index WHERE id = OLD.id; END;
CREATE TABLE IF NOT EXISTS review_index (
    id TEXT PRIMARY KEY, seq INTEGER, unit_id TEXT, content_hash TEXT, score REAL
);
CREATE INDEX IF NOT EXISTS review_index_unit ON review_index (unit_id, content_hash, seq);
CREATE TRIGGER IF NOT EXISTS review_index_on_insert AFTER INSERT ON reviews BEGIN
    INSERT OR REPLACE INTO review_index (id, seq, unit_id, content_hash, score) VALUES (
        NEW.id, NEW.rowid, NEW.unit_id, json_extract(NEW.data, '$.content_hash'),
        json_extract(NEW.data, '$.score'));
END;
CREATE TRIGGER IF NOT EXISTS review_index_on_delete AFTER DELETE ON reviews
    BEGIN DELETE FROM review_index WHERE id = OLD.id; END;
CREATE TABLE IF NOT EXISTS trajectory_index (
    id TEXT PRIMARY KEY, task TEXT, outcome TEXT, steps INTEGER, task_family TEXT,
    project TEXT, created_at TEXT, tags TEXT
);
CREATE TRIGGER IF NOT EXISTS trajectory_index_on_insert AFTER INSERT ON trajectories BEGIN
    INSERT OR REPLACE INTO trajectory_index SELECT NEW.id, {summary};
END;
CREATE TRIGGER IF NOT EXISTS trajectory_index_on_update AFTER UPDATE ON trajectories BEGIN
    DELETE FROM trajectory_index WHERE id = OLD.id;
    INSERT OR REPLACE INTO trajectory_index SELECT NEW.id, {summary};
END;
CREATE TRIGGER IF NOT EXISTS trajectory_index_on_delete AFTER DELETE ON trajectories
    BEGIN DELETE FROM trajectory_index WHERE id = OLD.id; END;
""".replace(
    "{summary}",
    "json_extract(NEW.data, '$.task'), json_extract(NEW.data, '$.outcome'), "
    "json_array_length(NEW.data, '$.steps'), json_extract(NEW.data, '$.task_family'), "
    "json_extract(NEW.data, '$.project'), json_extract(NEW.data, '$.created_at'), "
    "json_extract(NEW.data, '$.tags')",
)
"""``unit_index``, ``review_index``, and ``trajectory_index`` hold what lists and aggregates
read, apart from the JSON payloads so a scan stays small. The triggers keep them right
whoever writes, an older version of this code included: a written unit's row is dropped, and
refilled from the unit by ``_sync_unit_index`` before the next read; a review's or a
trajectory's row is filled in SQL."""


def _facet_row(unit: ExperienceUnit) -> tuple[Any, ...]:
    """A unit's ``unit_index`` row, in column order."""
    evidence = list(dict.fromkeys(e.trajectory_id for e in unit.evidence))
    precedent = unit.guidance.trajectory_id if unit.guidance.kind == "precedent" else None
    return (
        unit.id,
        unit.status,
        unit.form,
        unit.origin,
        unit.title,
        json.dumps(list(unit.types)),
        unit.source,
        unit.task_family,
        unit.project,
        unit.reliability.mean,
        unit.updated_at.astimezone(UTC).isoformat(timespec="microseconds"),
        json.dumps(evidence),
        precedent,
        unit.content_hash(),
        "\n".join(
            p
            for p in (
                unit.title,
                unit.intent.text() if unit.intent else unit.goal,
                unit.guidance_text(),
            )
            if p
        ).lower(),
    )


_INSERT_FACETS = f"INSERT OR REPLACE INTO unit_index VALUES ({','.join('?' * 15)})"


def _in_clause(column: str, values: Sequence[Any], params: list[Any]) -> str:
    """``column IN (...)``, with ``None`` among ``values`` matching NULL."""
    present = [v for v in values if v is not None]
    params.extend(present)
    parts = [f"{column} IN ({','.join('?' * len(present))})"] if present else []
    if len(present) != len(values):
        parts.append(f"{column} IS NULL")
    return f"({' OR '.join(parts) or '0'})"


class _VectorIndex:
    """Normalized key vectors in memory, kept in step with this connection's own writes.

    Rows are appended into buffers that double when full, and a unit's rows are marked dead
    when its keys are replaced or deleted, so a write costs only its own keys: rebuilding the
    whole matrix from the database after every write made admitting N units O(N²). Dead rows
    are dropped once they outnumber the live ones. Each row carries its unit's code and its
    key kind's code, so a search ranks units with array operations, not a loop over rows."""

    def __init__(self, rows: Sequence[tuple[str, str, bytes]]) -> None:
        vecs = [np.frombuffer(blob, dtype=np.float32) for _, _, blob in rows]
        keep = list(range(len(rows)))
        if len({v.shape[0] for v in vecs}) > 1:  # mixed embedders: keep the most recent dim
            keep = [i for i, v in enumerate(vecs) if v.shape[0] == vecs[-1].shape[0]]
        self.dim = vecs[keep[-1]].shape[0] if keep else 0
        self.unit_ids: list[str] = []
        self._code: dict[str, int] = {}
        self.rows: dict[str, list[int]] = {}
        self._base: np.ndarray | None = None
        self._allocate(max(len(keep), 16))
        self.size = len(keep)
        self.dead = 0
        for row, i in enumerate(keep):
            v = vecs[i]
            norm = float(np.linalg.norm(v))
            self.matrix[row] = v / norm if norm else v
            unit_id, kind = rows[i][0], rows[i][1]
            self.units[row] = self._unit_code(unit_id)
            self.kinds[row] = _KIND_CODE.get(kind, len(_KINDS))
            self.rows.setdefault(unit_id, []).append(row)

    @classmethod
    def from_packed(cls, packed: Packed) -> _VectorIndex:
        matrix, labels = packed
        index = cls([])
        index.size, index.dim = matrix.shape
        index._base = matrix
        index._allocate(index.size + 16)
        for row, (unit_id, kind) in enumerate(labels):
            index.units[row] = index._unit_code(unit_id)
            index.kinds[row] = _KIND_CODE.get(kind, len(_KINDS))
            index.rows.setdefault(unit_id, []).append(row)
        return index

    def _allocate(self, capacity: int) -> None:
        # The mapped prefix stays read-only. Only newly admitted keys need private memory.
        self._offset = 0 if self._base is None else len(self._base)
        self.matrix = np.zeros((capacity - self._offset, self.dim), dtype=np.float32)
        self.units = np.zeros(capacity, dtype=np.int64)
        self.kinds = np.zeros(capacity, dtype=np.int8)
        self.alive = np.ones(capacity, dtype=bool)

    def _unit_code(self, unit_id: str) -> int:
        code = self._code.get(unit_id)
        if code is None:
            code = self._code[unit_id] = len(self.unit_ids)
            self.unit_ids.append(unit_id)
        return code

    def add(self, unit_id: str, kind: str, vector: np.ndarray) -> bool:
        """Append one key's vector; False when its dimension differs, so the caller rebuilds
        (the rebuild keeps the most recent dimension, as a fresh load would)."""
        if self.size == 0 and self.dead == 0 and vector.shape[0] != self.dim:
            self.dim = vector.shape[0]
            self._allocate(16)
        if vector.shape[0] != self.dim:
            return False
        if self.size == len(self.units):
            old = (self.matrix, self.units, self.kinds, self.alive)
            extra = len(self.matrix)
            self._allocate(self.size + (extra if extra < 32768 else extra // 4))
            for new, previous in zip((self.matrix, self.units, self.kinds, self.alive), old,
                                     strict=True):
                new[: len(previous)] = previous
        row = self.size
        self.matrix[row - self._offset] = _normalized(vector[None, :])[0]
        self.units[row] = self._unit_code(unit_id)
        self.kinds[row] = _KIND_CODE.get(kind, len(_KINDS))
        self.alive[row] = True
        self.rows.setdefault(unit_id, []).append(row)
        self.size += 1
        return True

    def remove(self, unit_id: str) -> None:
        for row in self.rows.pop(unit_id, []):
            self.alive[row] = False
            self.dead += 1
        if self.dead > max(1024, self.size - self.dead):
            self._compact()

    def _compact(self) -> None:
        keep = np.flatnonzero(self.alive[: self.size])
        base, offset = self._base, self._offset
        matrix, units, kinds = self.matrix, self.units, self.kinds
        self._base = None
        self._allocate(max(len(keep), 16))
        split = np.searchsorted(keep, offset)
        if base is not None:
            self.matrix[:split] = base[keep[:split]]
        self.matrix[split : len(keep)] = matrix[keep[split:] - offset]
        self.units[: len(keep)] = units[keep]
        self.kinds[: len(keep)] = kinds[keep]
        self.size = len(keep)
        self.dead = 0
        self.rows = {}
        for row, code in enumerate(self.units[: self.size].tolist()):
            self.rows.setdefault(self.unit_ids[code], []).append(row)

    def similarities(self, query: np.ndarray) -> np.ndarray:
        if not self.size or self.dim != query.shape[0]:
            return np.empty(0)
        scores = np.empty(self.size, dtype=np.float64)
        if self._base is not None:
            scores[: self._offset] = self._base @ query
        if self.size > self._offset:
            scores[self._offset :] = self.matrix[: self.size - self._offset] @ query
        return scores

    def rank(
        self,
        scores: np.ndarray,
        limit: int,
        kind_weights: Mapping[KeyKind, float] | None,
    ) -> list[tuple[str, float]]:
        """Each unit's best weighted similarity over its live keys, highest first; ties keep
        the order of the units' first matching rows. A key whose kind weighs 0 is skipped."""
        n = self.size
        if not scores.size:
            return []
        valid = self.alive[:n].copy()
        if kind_weights is not None:
            table = np.array(
                [float(kind_weights.get(k, 1.0)) for k in _KINDS] + [1.0], dtype=np.float64
            )
            weights = table[self.kinds[:n]]
            valid &= weights > 0
            scores = np.where(scores > 0, scores * weights, scores)
        rows = np.flatnonzero(valid)
        if rows.size == 0:
            return []
        codes = self.units[rows]
        best = np.full(len(self.unit_ids), -np.inf, dtype=np.float64)
        np.maximum.at(best, codes, scores[rows])
        first = np.full(len(self.unit_ids), n, dtype=np.int64)
        np.minimum.at(first, codes, rows)
        present = np.flatnonzero(first < n)
        order = present[np.lexsort((first[present], -best[present]))][:limit]
        return [(self.unit_ids[c], float(best[c])) for c in order.tolist()]


_KINDS: tuple[str, ...] = get_args(KeyKind)
_KIND_CODE = {kind: code for code, kind in enumerate(_KINDS)}


def _normalized(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(norms == 0, np.float32(1.0), norms)).astype(np.float32)


class _DecisionIndex:
    """One weighted mean of unit-length fields per member, plus independent node rows.

    A dot product against the mean equals the weighted mean of cosine scores.
    Do not normalize the mean: that would favor units with disagreeing fields.
    """

    def __init__(self, conn: sqlite3.Connection, dim: int, condition_weight: float):
        self.key = (conn.execute("PRAGMA data_version").fetchone()[0], dim, condition_weight)
        members: dict[str, list[str]] = {}
        for uid, pid in conn.execute("SELECT unit_id,point_id FROM decision_members"):
            members.setdefault(pid, []).append(uid)
        self.points = sorted(members)
        positions = {pid: i for i, pid in enumerate(self.points)}
        self.goals = np.zeros((len(self.points), dim), dtype=np.float32)
        owners = conn.execute(
            "SELECT unit_id FROM keys WHERE kind IN ('goal','guidance','condition') "
            "AND vector IS NOT NULL UNION SELECT unit_id FROM decision_members ORDER BY 1"
        )
        self.units = [uid for (uid,) in owners if uid not in members]
        codes = {uid: i for i, uid in enumerate(self.units)}
        self.matrix = np.zeros((len(codes), dim), dtype=np.float32)
        totals = np.zeros(len(codes), dtype=np.float32)
        weights = {"goal": 2.0, "guidance": 1.0, "condition": 3.0 * condition_weight}
        rows = conn.execute(
            "SELECT unit_id,kind,vector FROM keys WHERE kind IN ('goal','guidance','condition') "
            "AND vector IS NOT NULL AND length(vector)=? ORDER BY seq",
            (dim * 4,),
        )
        for owner, kind, blob in rows:
            weight = weights[kind]
            if not weight:
                continue
            vector = np.frombuffer(blob, dtype=np.float32)
            norm = np.linalg.norm(vector)
            if not norm or not np.isfinite(norm):
                continue
            vector = vector / norm
            if owner in positions:
                self.goals[positions[owner]] = vector
            contribution = weight * vector
            for uid in members.get(owner, (owner,)):
                code = codes[uid]
                self.matrix[code] += contribution
                totals[code] += weight
        self.matrix /= np.where(totals == 0, 1.0, totals)[:, None]

    def search(
        self, query: np.ndarray, limit: int, *, nodes: bool
    ) -> list[tuple[str, float]]:
        matrix, ids = (self.goals, self.points) if nodes else (self.matrix, self.units)
        values = matrix @ query
        order = np.argsort(-values, kind="stable")
        return [(ids[i], float(values[i])) for i in order[values[order] > 0][:limit]]


class SQLiteGraphStore:
    """``SQLiteGraphStore("exp.db")`` for a file, ``SQLiteGraphStore(":memory:")`` for tests."""

    def __init__(self, path: str | Path = ":memory:", *, cache_vectors: bool = False) -> None:
        self.path = str(path)
        self._cache_vectors = cache_vectors and self.path != ":memory:"
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        # Reject future layouts before changing the journal, schema or metadata.
        if self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
        ).fetchone():
            version = self.get_meta("schema_version")
            if version and (not version.isdigit() or int(version) > int(SCHEMA_VERSION)):
                self._conn.close()
                raise ValueError(f"unsupported schema version {version}")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._depth = 0
        self.mechanism_id: str | None = None
        self._vector_cache: _VectorIndex | None = None
        self._decision_cache: _DecisionIndex | None = None
        self._member_cache: MemberIndex | None = None
        self._nodes_dirty = False
        self._coverage_revision = None
        self._vector_data_version: int | None = None
        self._conn.executescript(_SCHEMA)
        self._ensure_usage_episode_index()
        self._ensure_trajectory_tags()
        self._conn.execute(
            "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
            (SCHEMA_VERSION,),
        )
        version = self.get_meta("schema_version")
        if version not in ("10", SCHEMA_VERSION):
            self._migrate(version)
        self._fill_review_index()
        self._fill_trajectory_index()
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

    def _ensure_trajectory_tags(self) -> None:
        """``trajectories.tags`` copies each trajectory's tags (a JSON array) out of its payload,
        so counting reading runs needs no trajectory parsed; older files are backfilled once."""
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(trajectories)")}
        if "tags" not in cols:
            with self.transaction():
                self._conn.execute("ALTER TABLE trajectories ADD COLUMN tags TEXT")
                self._conn.execute("UPDATE trajectories SET tags = json_extract(data, '$.tags')")

    def _fill_trajectory_index(self) -> None:
        """Trajectories stored before ``trajectory_index`` existed get their rows."""
        missing = "SELECT 1 FROM trajectories WHERE id NOT IN (SELECT id FROM trajectory_index)"
        if self._conn.execute(f"{missing} LIMIT 1").fetchone() is None:
            return
        with self.transaction():
            self._conn.execute(
                """INSERT OR REPLACE INTO trajectory_index
                   SELECT id, json_extract(data, '$.task'), json_extract(data, '$.outcome'),
                          json_array_length(data, '$.steps'),
                          json_extract(data, '$.task_family'), json_extract(data, '$.project'),
                          json_extract(data, '$.created_at'), json_extract(data, '$.tags')
                   FROM trajectories WHERE id NOT IN (SELECT id FROM trajectory_index)"""
            )

    def _fill_review_index(self) -> None:
        """Reviews stored before ``review_index`` existed get their rows."""
        missing = "SELECT 1 FROM reviews WHERE id NOT IN (SELECT id FROM review_index) LIMIT 1"
        if self._conn.execute(missing).fetchone() is None:
            return
        with self.transaction():
            self._conn.execute(
                """INSERT OR REPLACE INTO review_index (id, seq, unit_id, content_hash, score)
                   SELECT id, rowid, unit_id, json_extract(data, '$.content_hash'),
                          json_extract(data, '$.score')
                   FROM reviews WHERE id NOT IN (SELECT id FROM review_index)"""
            )

    def _sync_unit_index(self) -> None:
        """Refill the ``unit_index`` rows of units written since their row was made (all of
        them, the first time a library from before schema 7 is read). Call under the lock."""
        stale = [
            r[0]
            for r in self._conn.execute(
                "SELECT id FROM units WHERE id NOT IN (SELECT id FROM unit_index)"
            ).fetchall()
        ]
        if not stale:
            return
        with self.transaction():
            for start in range(0, len(stale), 500):
                chunk = stale[start : start + 500]
                rows = self._conn.execute(
                    f"SELECT data FROM units WHERE id IN ({','.join('?' * len(chunk))})", chunk
                ).fetchall()
                self._conn.executemany(
                    _INSERT_FACETS,
                    [_facet_row(ExperienceUnit.model_validate_json(r[0])) for r in rows],
                )

    def _migrate(self, version: str | None) -> None:
        """Version 2 stores index keys in FTS5 as word-segmented text (see ``agentexp.text``);
        earlier libraries are re-tokenized from their stored key text. Version 3 keeps reviews
        as their own records; a review stored inside a unit moves to the ``reviews`` table.
        Version 4 adds projects and sessions; their tables are created with the schema, and
        units and trajectories stored before it have no project (general). Version 5 indexes
        ``usage.episode_id`` and removes stale index keys left on retired or rejected units.
        Version 6 adds ``kind`` to ``keys_fts`` for field-weighted lexical search. Version 7
        adds ``unit_index``, ``review_index``, and ``trajectory_index``: review and trajectory
        rows are filled on open, unit rows on first read. Version 8 adds decision points
        and membership tables. Version 9 aligns FTS rowids with key sequence numbers
        so replacing one owner's keys no longer scans the entire full-text table.
        Version 10 adds independent intents and node revisions through the schema."""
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
            if before < 9:
                self._rebuild_fts()
                self.set_meta("fts_segmenter", segmenter_name())
            self.set_meta("schema_version", SCHEMA_VERSION)

    def _rebuild_fts(self) -> None:
        self._conn.execute("DROP TABLE IF EXISTS keys_fts")
        self._conn.execute(
            "CREATE VIRTUAL TABLE keys_fts USING fts5 (text, unit_id UNINDEXED, kind UNINDEXED)"
        )
        rows = self._conn.execute("SELECT seq, unit_id, kind, text FROM keys ORDER BY seq")
        for seq, unit_id, kind, text in rows:
            self._conn.execute(
                "INSERT INTO keys_fts (rowid, text, unit_id, kind) VALUES (?, ?, ?, ?)",
                (seq, " ".join(content_words(text)), unit_id, kind),
            )

    def _remove_key_rows(self, unit_id: str) -> None:
        self._conn.execute(
            "DELETE FROM keys_fts WHERE rowid IN (SELECT seq FROM keys WHERE unit_id = ?)",
            (unit_id,),
        )
        self._conn.execute("DELETE FROM keys WHERE unit_id = ?", (unit_id,))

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
                self._decision_cache = None
                self._member_cache = None
                self._coverage_revision = None
                raise
            else:
                self._depth = depth
                self._conn.execute("COMMIT" if depth == 0 else f"RELEASE {savepoint}")

    def revision(self) -> tuple[int, int]:
        """``PRAGMA data_version`` (bumped by other connections' commits) with this
        connection's ``total_changes`` (its own writes, rolled back ones included)."""
        with self._lock:
            data_version = self._conn.execute("PRAGMA data_version").fetchone()[0]
            return data_version, self._conn.total_changes

    def close(self) -> None:
        with self._lock:
            self._vector_cache = None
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
            if unit.id.startswith("dp_") and self.get_decision_point(unit.id):
                raise ValueError("a decision point already owns this ID")
            point = self.decision_point_for(unit.id)
            intent = self.get_intent(unit.id)
            previous = self.get_unit(unit.id) if intent else None
            if intent and (
                unit.status != "admitted"
                or (unit.intent is not None and unit.intent != intent)
                or (unit.intent is None and previous and previous.intent)
                or (not unit.intent and intent.source_hash != IntentProfile.fingerprint(unit))
            ):
                self._conn.execute("DELETE FROM experience_intents WHERE unit_id=?", (unit.id,))
                self._member_cache = None
            goal_changed = bool(
                not unit.intent
                and point
                and point.goal != unit.goal
                and (previous_unit := self.get_unit(unit.id))
                and previous_unit.goal != unit.goal
            )
            if point and (
                unit.status != "admitted"
                or point.project != unit.project
                or point.granularity != unit.granularity
                or goal_changed
            ):
                previous = self.keys(point.id)[0]
                if unit.intent and unit.status != "admitted":
                    self._conn.execute(
                        "INSERT INTO decision_changes(point_id,unit_id,operation,data) "
                        "VALUES(?,?,?,?)",
                        (point.id, unit.id, "archive", point.model_dump_json()),
                    )
                self._unbind_decision(unit.id, point.id)
                if unit.status == "admitted" and not goal_changed:
                    target = self._point_named(unit, point.goal)
                    if target is None:
                        target = DecisionPoint.for_unit(
                            unit.model_copy(update={"goal": point.goal})
                        ).model_copy(update={"description": point.description})
                    self._attach_decision(unit, previous, target)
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
            self._coverage_revision = None
            self._conn.execute(_INSERT_FACETS, _facet_row(unit))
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
            if unit.status == "admitted" and unit.intent and unit.intent != intent:
                self.put_intent(unit.id, unit.intent, None)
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

    def unit_counts(self) -> tuple[dict[str, int], dict[str, int]]:
        """Counts of units by status, and counts of admitted units by form."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, form, COUNT(*) FROM units GROUP BY status, form"
            ).fetchall()
        by_status: dict[str, int] = {}
        by_form: dict[str, int] = {}
        for status, form, count in rows:
            by_status[status] = by_status.get(status, 0) + count
            if status == "admitted":
                by_form[form] = by_form.get(form, 0) + count
        return by_status, by_form

    def unit_facets(
        self,
        *,
        status: Status | Sequence[Status] | None = None,
        projects: Sequence[str | None] | None = None,
    ) -> list[UnitFacets]:
        clauses, params = self._unit_filter(status=status, projects=projects)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            self._sync_unit_index()
            rows = self._conn.execute(
                f"""SELECT i.id, i.title, i.status, i.form, i.origin, i.types, i.source,
                       i.task_family, i.project, i.reliability, i.updated_at, i.evidence,
                       i.precedent,
                       (SELECT r.score FROM review_index r WHERE r.unit_id = i.id
                          AND r.content_hash = i.content_hash ORDER BY r.seq DESC LIMIT 1)
                    FROM unit_index i JOIN units u ON u.id = i.id {where}
                    ORDER BY u.rowid""",
                params,
            ).fetchall()
        return [
            UnitFacets(
                id=r[0], title=r[1], status=r[2], form=r[3], origin=r[4],
                types=json.loads(r[5]), source=r[6], task_family=r[7], project=r[8],
                reliability=r[9], updated_at=r[10], evidence_trajectories=json.loads(r[11]),
                precedent_trajectory=r[12], review=r[13],
            )
            for r in rows
        ]  # fmt: skip

    def find_units(
        self,
        *,
        status: Status | Sequence[Status] | None = None,
        form: Form | None = None,
        task_family: str | None = None,
        projects: Sequence[str | None] | None = None,
        text: str | None = None,
        level: int | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> tuple[list[ExperienceUnit], int]:
        clauses, params = self._unit_filter(status=status, projects=projects)
        if form is not None:
            clauses.append("i.form = ?")
            params.append(form)
        if task_family is not None:
            clauses.append("i.task_family = ?")
            params.append(task_family)
        if text:
            clauses.append("instr(i.search, ?) > 0")
            params.append(text.lower())
        if level is not None:
            # Read from the payload: units stored before levels have none and are level 1.
            clauses.append("COALESCE(json_extract(u.data, '$.level'), 1) = ?")
            params.append(level)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            self._sync_unit_index()
            total = self._conn.execute(
                f"SELECT COUNT(*) FROM unit_index i JOIN units u ON u.id = i.id {where}", params
            ).fetchone()[0]
            rows = self._conn.execute(
                f"""SELECT u.data FROM unit_index i JOIN units u ON u.id = i.id {where}
                    ORDER BY i.updated_at DESC, u.rowid LIMIT ? OFFSET ?""",
                [*params, -1 if limit is None else limit, offset],
            ).fetchall()
        return [ExperienceUnit.model_validate_json(r[0]) for r in rows], total

    @staticmethod
    def _unit_filter(
        *,
        status: Status | Sequence[Status] | None,
        projects: Sequence[str | None] | None,
    ) -> tuple[list[str], list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            statuses = [status] if isinstance(status, str) else list(status)
            clauses.append(_in_clause("i.status", statuses, params))
        if projects is not None:
            clauses.append(_in_clause("i.project", list(projects), params))
        return clauses, params

    def history(self, unit_id: str) -> list[HistoryRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT data FROM history WHERE unit_id = ? ORDER BY seq", (unit_id,)
            ).fetchall()
            promotion = self._conn.execute(
                "SELECT version,data FROM intent_at_upgrade WHERE unit_id=?", (unit_id,)
            ).fetchone()
        records = [HistoryRecord.model_validate_json(r[0]) for r in rows]
        if promotion:
            # A metadata-only promotion did not create a new unit version. Restore the
            # semantic snapshot even if a later edit replaced the searchable projection.
            for record in records:
                if record.version == promotion[0] and not record.snapshot.get("intent"):
                    record.snapshot["intent"] = json.loads(promotion[1])
        return records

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
            point = self.decision_point_for(unit_id)
            if point:
                self._unbind_decision(unit_id, point.id)
            self._conn.execute("DELETE FROM units WHERE id = ?", (unit_id,))
            self._conn.execute("DELETE FROM decision_changes WHERE unit_id=?", (unit_id,))
            self._conn.execute("DELETE FROM history WHERE unit_id = ?", (unit_id,))
            self._remove_key_rows(unit_id)
            self._conn.execute("DELETE FROM relations WHERE src = ? OR dst = ?", (unit_id, unit_id))
            self._conn.execute("DELETE FROM reviews WHERE unit_id = ?", (unit_id,))
            self._conn.execute(
                "INSERT INTO history (unit_id, version, data) VALUES (?, ?, ?)",
                (unit_id, tombstone.version, tombstone.model_dump_json()),
            )
            self._index_keys(unit_id, [])
        return tombstone

    # --- trajectories ---------------------------------------------------------------------

    def put_trajectory(self, trajectory: Trajectory) -> None:
        with self.transaction():
            self._conn.execute(
                """INSERT INTO trajectories (id, data, tags) VALUES (?, ?, ?)
                   ON CONFLICT (id) DO UPDATE SET data = excluded.data, tags = excluded.tags""",
                (trajectory.id, trajectory.model_dump_json(), json.dumps(trajectory.tags)),
            )

    def get_trajectory(self, trajectory_id: str) -> Trajectory | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM trajectories WHERE id = ?", (trajectory_id,)
            ).fetchone()
        return Trajectory.model_validate_json(row[0]) if row else None

    def trajectory_count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM trajectories").fetchone()[0]

    def trajectory_summaries(
        self,
        *,
        projects: Sequence[str | None] | None = None,
        outcome: str | None = None,
        without_tags: Sequence[str] = (),
    ) -> list[TrajectorySummary]:
        clauses: list[str] = []
        params: list[Any] = []
        if projects is not None:
            clauses.append(_in_clause("i.project", list(projects), params))
        if outcome is not None:
            clauses.append("i.outcome = ?")
            params.append(outcome)
        if without_tags:
            clauses.append(
                "NOT EXISTS (SELECT 1 FROM json_each(i.tags) "
                f"WHERE value IN ({','.join('?' * len(without_tags))}))"
            )
            params.extend(without_tags)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"""SELECT i.id, i.task, i.outcome, i.steps, i.task_family, i.project,
                       i.created_at, i.tags
                    FROM trajectory_index i JOIN trajectories t ON t.id = i.id {where}
                    ORDER BY t.rowid DESC""",
                params,
            ).fetchall()
        return [
            TrajectorySummary(
                id=r[0], task=r[1], outcome=r[2], steps=r[3] or 0, task_family=r[4],
                project=r[5], created_at=r[6], tags=json.loads(r[7]) if r[7] else [],
            )
            for r in rows
        ]  # fmt: skip

    def trajectory_tags(self, trajectory_ids: Iterable[str]) -> dict[str, list[str]]:
        ids = list(dict.fromkeys(trajectory_ids))
        found: dict[str, list[str]] = {}
        with self._lock:
            for start in range(0, len(ids), 500):
                chunk = ids[start : start + 500]
                # A row written by an older version without the column falls back to the payload.
                rows = self._conn.execute(
                    "SELECT id, COALESCE(tags, json_extract(data, '$.tags')) FROM trajectories "
                    f"WHERE id IN ({','.join('?' * len(chunk))})",
                    chunk,
                ).fetchall()
                for tid, tags in rows:
                    found[tid] = json.loads(tags) if tags else []
        return found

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

    def get_intent(self, uid: str) -> IntentProfile | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM experience_intents WHERE unit_id=?", (uid,)
            ).fetchone()
            return IntentProfile.model_validate_json(row[0]) if row else None

    def intent_vector(self, unit_id: str, text: str) -> list[float] | None:
        """Reuse an existing projection only when its serialized question still matches."""
        with self._lock:
            row = self._conn.execute(
                "SELECT data, vector FROM experience_intents WHERE unit_id=?", (unit_id,)
            ).fetchone()
            if (
                row
                and row[1]
                and not len(row[1]) % 4
                and IntentProfile.model_validate_json(row[0]).text() == text
            ):
                vector = np.frombuffer(row[1], dtype=np.float32)
                if vector.any() and np.isfinite(vector).all():
                    return vector.tolist()
        return None

    def put_intent(self, uid: str, profile: IntentProfile, vector: Sequence[float] | None) -> None:
        """Write a derived index projection without changing unit or review versions."""
        with self.transaction():
            unit = self.get_unit(uid)
            if not unit or unit.status != "admitted":
                raise ValueError("intent needs an admitted unit")
            if (unit.intent and unit.intent != profile) or (
                not unit.intent and profile.source_hash != IntentProfile.fingerprint(unit)
            ):
                raise ValueError("stale intent input")
            blob = None
            if vector is not None:
                item = np.asarray(vector, dtype=np.float32)
                if item.ndim != 1 or not item.any() or not np.isfinite(item).all():
                    raise ValueError("invalid intent vector")
                blob = item.tobytes()
            self._conn.execute("DELETE FROM experience_intents WHERE unit_id=?", (uid,))
            cursor = self._conn.execute(
                "INSERT INTO experience_intents(unit_id,data,vector) VALUES(?,?,?)",
                (uid, profile.model_dump_json(), blob),
            )
            self._conn.execute(
                "INSERT INTO intent_fts(rowid,text,unit_id) VALUES(?,?,?)",
                (cursor.lastrowid, " ".join(content_words(profile.text())), uid),
            )
            self._member_cache = None
            self._coverage_revision = None

    def has_pending_intents(self) -> bool:
        with self._lock:
            revision = self._conn.execute("PRAGMA data_version").fetchone()[0]
            if self._coverage_revision != revision:
                self._sparse = bool(
                    self._conn.execute(
                        "SELECT 1 FROM units u LEFT JOIN experience_intents i ON u.id=i.unit_id "
                        "WHERE u.status='admitted' AND (i.unit_id IS NULL OR i.vector IS NULL) "
                        "LIMIT 1"
                    ).fetchone()
                )
                self._coverage_revision = revision
            return self._sparse

    def search_independent(
        self,
        text: str,
        vector: Sequence[float] | None,
        *,
        limit: int = 40,
        node_weight: float = 0.0,
        expand_nodes: bool = True,
        lexical: bool = True,
        guided_recall: bool = False,
        cross_recall: bool = False,
        include_pending: bool = False,
    ) -> list[tuple[str, float, float]]:
        """Return member ID, ranking score and direct semantic affinity."""
        if not 0 <= node_weight <= 1:
            raise ValueError("node_weight must be between zero and one")
        if limit <= 0:
            return []
        with self._lock:
            if vector is None:
                ids = MemberIndex.lexical(self._conn, text, limit) if lexical else []
                return [(uid, 1.0 / (1 + rank), 0.0) for rank, uid in enumerate(ids)]
            version = self._conn.execute("PRAGMA data_version").fetchone()[0]
            pending = include_pending and self.has_pending_intents()
            cache_key = (len(vector), version, pending)
            if self._member_cache is None or self._member_cache.key != cache_key:
                if (
                    not pending
                    and not self._conn.execute(
                        "SELECT 1 FROM experience_intents WHERE length(vector)=? LIMIT 1",
                        (len(vector) * 4,),
                    ).fetchone()
                ):
                    return []
                self._member_cache = MemberIndex(self._conn, len(vector), version, pending=pending)
                self._nodes_dirty = False
            elif self._nodes_dirty:
                self._member_cache.refresh_nodes(self._conn)
                self._nodes_dirty = False
            return self._member_cache.search(
                self._conn,
                text,
                vector,
                limit=limit,
                node_weight=node_weight,
                expand_nodes=expand_nodes,
                lexical=lexical,
                guided_recall=guided_recall,
                cross_recall=cross_recall,
            )

    def _point_named(self, unit: ExperienceUnit, name: str) -> DecisionPoint | None:
        row = self._conn.execute(
            "SELECT data FROM decision_points WHERE json_extract(data,'$.goal')=? "
            "AND json_extract(data,'$.granularity')=? "
            "AND json_quote(json_extract(data,'$.project'))=json_quote(?)",
            (name, unit.granularity, unit.project),
        ).fetchone()
        return DecisionPoint.model_validate_json(row[0]) if row else None

    def revise_decision(
        self, previous: DecisionPoint, updated: DecisionPoint, key: IndexKey
    ) -> DecisionPoint:
        """Rename a node in place. Its ID, memberships and member indexes stay fixed."""
        with self.transaction():
            if self.get_decision_point(previous.id) != previous:
                raise ValueError("stale decision point")
            expected = previous.model_copy(update={
                "goal": updated.goal, "description": updated.description,
                "version": previous.version + 1,
            })
            if (
                updated != expected or not updated.goal.strip()
                or key.kind != "goal" or key.text != updated.index_text()
            ):
                raise ValueError("invalid decision revision")
            member = self.get_unit(self.decision_members(previous.id)[0])
            if (
                member and (other := self._point_named(member, updated.goal))
                and other.id != previous.id
            ):
                raise ValueError("decision name already in use")
            self._conn.execute(
                "INSERT INTO decision_changes(point_id,operation,data) VALUES(?,?,?)",
                (previous.id, "revise", previous.model_dump_json()),
            )
            self._conn.execute(
                "UPDATE decision_points SET data=? WHERE id=?",
                (updated.model_dump_json(), previous.id),
            )
            self._replace_keys(previous.id, [key])
            return updated

    def assign_decision(self, uid: str, name: str, key: IndexKey) -> DecisionPoint:
        """Move a member between questions without rewriting the experience."""
        with self.transaction():
            unit = self.get_unit(uid)
            if not unit or unit.status != "admitted" or not self.get_intent(uid):
                raise ValueError("prepare the independent intent before assignment")
            if not name.strip() or key.kind != "goal":
                raise ValueError("invalid decision assignment")
            current = self.decision_point_for(uid)
            point = self._point_named(unit, name)
            if point is None:
                point = DecisionPoint.for_unit(unit.model_copy(update={"goal": name}))
            if current == point:
                return current
            if key.text not in (point.goal, point.index_text()):
                raise ValueError("decision key differs from its label")
            if current:
                self._unbind_decision(uid, current.id)
            point = self._attach_decision(unit, key, point)
            self._drop_local_goal(uid)
            self._conn.execute(
                "INSERT INTO decision_changes(point_id,unit_id,operation,data) VALUES(?,?,?,?)",
                (point.id, uid, "assign", current.model_dump_json() if current else "null"),
            )
            return point

    def decision_point_for(self, unit_id: str) -> DecisionPoint | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT p.data FROM decision_members m JOIN decision_points p ON p.id=m.point_id "
                "WHERE m.unit_id=?",
                (unit_id,),
            ).fetchone()
            return DecisionPoint.model_validate_json(row[0]) if row else None

    def get_decision_point(self, point_id: str) -> DecisionPoint | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM decision_points WHERE id=?", (point_id,)
            ).fetchone()
            return DecisionPoint.model_validate_json(row[0]) if row else None

    def list_decision_points(self) -> list[DecisionPoint]:
        with self._lock:
            return [
                DecisionPoint.model_validate_json(row[0])
                for row in self._conn.execute("SELECT data FROM decision_points ORDER BY id")
            ]

    def decision_members(self, point_id: str) -> list[str]:
        with self._lock:
            return [
                row[0]
                for row in self._conn.execute(
                    "SELECT unit_id FROM decision_members WHERE point_id=? ORDER BY unit_id",
                    (point_id,),
                )
            ]

    def _unbind_decision(self, uid: str, pid: str) -> None:
        self._decision_cache = None
        self._nodes_dirty = True
        self._conn.execute("DELETE FROM decision_members WHERE unit_id=?", (uid,))
        if not self._conn.execute(
            "SELECT 1 FROM decision_members WHERE point_id=? LIMIT 1", (pid,)
        ).fetchone():
            self._conn.execute("DELETE FROM decision_points WHERE id=?", (pid,))
            self._replace_keys(pid, [])

    def _attach_decision(
        self, unit: ExperienceUnit, key: IndexKey, point: DecisionPoint | None = None
    ) -> DecisionPoint:
        self._decision_cache = None
        self._nodes_dirty = True
        point = point or self._point_named(unit, key.text) or DecisionPoint.for_unit(unit)
        if (existing := self.get_decision_point(point.id)) and existing != point:
            point = point.model_copy(update={"id": new_id("dp")})
        if self.get_unit(point.id):
            raise ValueError("a unit already owns this decision point ID")
        created = self._conn.execute(
            "INSERT OR IGNORE INTO decision_points(id,data) VALUES (?,?)",
            (point.id, point.model_dump_json()),
        ).rowcount
        if created:
            self._replace_keys(point.id, [key], new=True)
        self._conn.execute(
            "INSERT INTO decision_members(unit_id,point_id) VALUES (?,?)", (unit.id, point.id)
        )
        return point

    def bind_decision_point(self, unit_id: str, key: IndexKey) -> DecisionPoint:
        """Move goal indexing to the scoped node. Members keep only non-goal keys."""
        with self.transaction():
            unit = self.get_unit(unit_id)
            if (
                not unit
                or unit.status != "admitted"
                or not unit.goal
                or (key.kind != "goal" or key.text != unit.goal)
            ):
                raise ValueError("expected the current goal of an admitted unit")
            existing = self.decision_point_for(unit_id)
            if existing:
                return existing
            point = self._attach_decision(unit, key)
            self._drop_local_goal(unit_id)
            return point

    def _drop_local_goal(self, unit_id: str) -> None:
        if self._conn.execute(
            "SELECT 1 FROM keys WHERE unit_id=? AND kind='goal' LIMIT 1", (unit_id,)
        ).fetchone():
            # Preserve the sequence, FTS postings and vector blobs of unrelated keys.
            self._conn.execute(
                "DELETE FROM keys_fts WHERE rowid IN "
                "(SELECT seq FROM keys WHERE unit_id=? AND kind='goal')",
                (unit_id,),
            )
            removed = self._conn.execute(
                "DELETE FROM keys WHERE unit_id=? AND kind='goal'", (unit_id,)
            ).rowcount
            if removed and self._vector_cache is not None:
                kept = self._conn.execute(
                    "SELECT kind,vector FROM keys WHERE unit_id=? AND vector IS NOT NULL "
                    "ORDER BY seq",
                    (unit_id,),
                )
                self._index_keys(
                    unit_id, [(k, np.frombuffer(v, dtype=np.float32)) for k, v in kept]
                )

    def _bind_initial_intent(
        self, unit: ExperienceUnit, projection: IndexKey, hint: IndexKey | None
    ) -> None:
        """A legacy label alone cannot merge two distinct decision variables."""
        if hint and hint.text == unit.goal:
            point = self._point_named(unit, hint.text)
            if not point:
                self.bind_decision_point(unit.id, hint)
                return
            row = self._conn.execute(
                "SELECT i.data FROM decision_members m JOIN experience_intents i "
                "ON i.unit_id=m.unit_id WHERE m.point_id=? ORDER BY m.unit_id LIMIT 1",
                (point.id,),
            ).fetchone()
            if row and IntentProfile.model_validate_json(row[0]).text() == projection.text:
                self.bind_decision_point(unit.id, hint)
                return
        key = projection.model_copy(update={"kind": "goal"})
        self.assign_decision(unit.id, key.text, key)

    def archived_decision(self, unit: ExperienceUnit) -> DecisionPoint | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM decision_changes WHERE unit_id=? AND operation='archive' "
                "ORDER BY seq DESC LIMIT 1",
                (unit.id,),
            ).fetchone()
            if row:
                old = DecisionPoint.model_validate_json(row[0])
                point = self.get_decision_point(old.id) or old
                if (point.project, point.granularity) == (unit.project, unit.granularity):
                    return point
        return None

    def put_keys(self, unit_id: str, keys: Sequence[IndexKey]) -> None:
        with self.transaction():
            if unit_id.startswith("dp_") and self.get_decision_point(unit_id):
                raise ValueError("reindex a decision point through its members")
            # Intent travels in the same embedding batch, but has its own postings.
            projection = next((k for k in keys if k.kind == "intent"), None)
            if projection:
                unit = self.get_unit(unit_id)
                if not unit or not unit.intent or unit.intent.text() != projection.text:
                    raise ValueError("stale intent key")
                if unit.status == "admitted":
                    self.put_intent(unit_id, unit.intent, projection.vector)
                keys = [k for k in keys if k.kind != "intent"]
                goal = next((k for k in keys if k.kind == "goal"), None)
                if unit.status == "admitted" and not self.decision_point_for(unit_id):
                    archived = self.archived_decision(unit)
                    if archived and goal and goal.text == archived.index_text():
                        target = self._point_named(unit, archived.goal) or archived
                        self._attach_decision(unit, goal, target)
                    else:
                        self._bind_initial_intent(unit, projection, goal)
            point = self.decision_point_for(unit_id)
            if point:
                local = []
                for key in keys:
                    if key.kind == "goal" and key.text == point.index_text():
                        if self.keys(point.id)[0] != key:
                            self._replace_keys(point.id, [key])
                    elif key.kind != "goal":
                        local.append(key)
                keys = local
            self._replace_keys(unit_id, keys)

    def _replace_keys(self, unit_id: str, keys: Sequence[IndexKey], *, new: bool = False) -> None:
        if not new:
            self._remove_key_rows(unit_id)
        vectors: list[tuple[str, np.ndarray]] = []
        for key in keys:
            blob = None
            if key.vector is not None:
                array = np.asarray(key.vector, dtype=np.float32)
                vectors.append((key.kind, array))
                blob = array.tobytes()
            cursor = self._conn.execute(
                "INSERT INTO keys (unit_id, kind, text, vector) VALUES (?, ?, ?, ?)",
                (unit_id, key.kind, key.text, blob),
            )
            self._conn.execute(
                "INSERT INTO keys_fts (rowid, text, unit_id, kind) VALUES (?, ?, ?, ?)",
                (cursor.lastrowid, " ".join(content_words(key.text)), unit_id, key.kind),
            )
        self._index_keys(unit_id, vectors)

    def delete_keys(self, unit_id: str) -> None:
        with self.transaction():
            if unit_id.startswith("dp_") and self.get_decision_point(unit_id):
                raise ValueError("remove decision point memberships first")
            point = self.decision_point_for(unit_id)
            if point:
                self._unbind_decision(unit_id, point.id)
            self._conn.execute("DELETE FROM experience_intents WHERE unit_id=?", (unit_id,))
            self._replace_keys(unit_id, [])

    def keys(self, unit_id: str) -> list[IndexKey]:
        """Effective keys include the inherited decision key for existing consumers."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT kind,text,vector FROM keys WHERE unit_id="
                "(SELECT point_id FROM decision_members WHERE unit_id=?)",
                (unit_id,),
            ).fetchall()
            rows.extend(
                self._conn.execute(
                    "SELECT kind, text, vector FROM keys WHERE unit_id = ? ORDER BY seq", (unit_id,)
                )
            )
        return [
            IndexKey(
                kind=kind,
                text=text,
                vector=np.frombuffer(blob, dtype=np.float32).tolist() if blob else None,
            )
            for kind, text, blob in rows
        ]

    def _decision_hits(self, hits: list[tuple[str, float]], limit: int) -> list[tuple[str, float]]:
        """Expand point hits before rank fusion. Direct member matches break score ties."""
        points = [uid for uid, _ in hits if uid.startswith("dp_")]
        if not points:
            return hits[:limit]
        members: dict[str, list[str]] = {}
        with self._lock:
            for start in range(0, len(points), 500):
                batch = points[start : start + 500]
                slots = ",".join("?" * len(batch))
                for pid, uid in self._conn.execute(
                    f"SELECT point_id,unit_id FROM decision_members WHERE point_id IN ({slots}) "
                    "ORDER BY point_id,unit_id",
                    batch,
                ):
                    members.setdefault(pid, []).append(uid)
        direct = dict(hits)
        best: dict[str, float] = {}
        for uid, score in hits:
            for member in members.get(uid, [uid]):
                best[member] = max(best.get(member, float("-inf")), score)
        return sorted(
            best.items(), key=lambda x: (x[1], direct.get(x[0], float("-inf"))), reverse=True
        )[:limit]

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
        return self._decision_hits(sorted(best.items(), key=lambda kv: -kv[1]), limit)

    def search_vectors(
        self,
        vector: Sequence[float],
        *,
        limit: int = 20,
        kind_weights: Mapping[KeyKind, float] | None = None,
    ) -> list[tuple[str, float]]:
        query = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(query)
        if norm == 0:
            return []
        # Under the lock: a write updates the index in place.
        with self._lock:
            # A unit may occupy two owner slots (itself and its point).
            index = self._vectors()
            hits = index.rank(index.similarities(query / norm), 2 * limit, kind_weights)
            return self._decision_hits(hits, limit)

    def search_vectors_with_raw(
        self, vector: Sequence[float], *, limit: int, kind_weights: Mapping[KeyKind, float]
    ) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        """Rank raw and field-weighted hits from the same cosine scan and snapshot."""
        query = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(query)
        if norm == 0:
            return [], []
        with self._lock:
            index = self._vectors()
            scores = index.similarities(query / norm)
            raw = self._decision_hits(index.rank(scores, 2 * limit, None), limit)
            weighted = self._decision_hits(index.rank(scores, 2 * limit, kind_weights), limit)
            return raw, weighted

    def search_decision_vectors(
        self,
        vector: Sequence[float],
        *,
        limit: int = 20,
        condition_weight: float = 0.35,
        nodes: bool = False,
    ) -> list[tuple[str, float]]:
        """Return independent decision IDs or members scored before truncation."""
        if not 0 <= condition_weight <= 1:
            raise ValueError("condition_weight must be between zero and one")
        query = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(query)
        if limit <= 0 or query.ndim != 1 or not norm or not np.isfinite(norm):
            return []
        with self._lock:
            version = self._conn.execute("PRAGMA data_version").fetchone()[0]
            key = (version, len(query), condition_weight)
            if self._decision_cache is None or self._decision_cache.key != key:
                if not self._conn.execute(
                    "SELECT 1 FROM keys WHERE kind IN ('goal','condition','guidance') "
                    "AND length(vector)=? LIMIT 1",
                    (len(query) * 4,),
                ).fetchone():
                    return []
                self._decision_cache = _DecisionIndex(self._conn, len(query), condition_weight)
            return self._decision_cache.search(query / norm, limit, nodes=nodes)

    def _vectors(self) -> _VectorIndex:
        """The vector index, loaded from the database when there is none or another
        connection has committed since (``PRAGMA data_version`` changes only for those);
        this connection's own writes update it in place (``_index_keys``)."""
        data_version = self._conn.execute("PRAGMA data_version").fetchone()[0]
        if self._vector_cache is None or self._vector_data_version != data_version:
            # Drop a stale mapping before replacing the file on Windows.
            self._vector_cache = None
            packed = packed_vectors(self._conn, self.path) if self._cache_vectors else None
            if packed is not None:
                self._vector_cache = _VectorIndex.from_packed(packed)
            else:
                rows = self._conn.execute(
                    "SELECT unit_id, kind, vector FROM keys WHERE vector IS NOT NULL ORDER BY seq"
                ).fetchall()
                self._vector_cache = _VectorIndex(rows)
            self._vector_data_version = data_version
        return self._vector_cache

    def _index_keys(self, unit_id: str, vectors: Sequence[tuple[str, np.ndarray]]) -> None:
        """Replace a unit's rows in a loaded vector index after writing its keys. Nothing is
        loaded when there is no index yet: the next search loads one."""
        self._decision_cache = None
        if unit_id.startswith("dp_"):
            self._nodes_dirty = True
        else:
            self._member_cache = None
            self._coverage_revision = None
        index = self._vector_cache
        if index is None:
            return
        index.remove(unit_id)
        for kind, vector in vectors:
            if not index.add(unit_id, kind, vector):
                self._vector_cache = None
                return

    # --- reviews --------------------------------------------------------------------------

    def put_review(self, review: Review) -> None:
        with self.transaction():
            self._conn.execute(
                """INSERT INTO reviews (id, unit_id, data) VALUES (?, ?, ?)
                   ON CONFLICT (id) DO NOTHING""",
                (review.id, review.unit_id, review.model_dump_json()),
            )

    def rebind_review_hash(self, unit_id: str, old_hash: str, new_hash: str) -> None:
        """Carry existing reviews for ``old_hash`` forward to ``new_hash`` when a backfill
        populates metadata that did not alter the reviewed guidance or conditions."""
        if old_hash == new_hash:
            return
        with self.transaction():
            self._conn.execute(
                "UPDATE reviews SET data = json_set(data, '$.content_hash', ?) "
                "WHERE unit_id = ? AND json_extract(data, '$.content_hash') = ?",
                (new_hash, unit_id, old_hash),
            )
            self._conn.execute(
                "UPDATE review_index SET content_hash = ? WHERE unit_id = ? AND content_hash = ?",
                (new_hash, unit_id, old_hash),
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

    def latest_reviews(self, wanted: Mapping[str, str]) -> dict[str, Review]:
        ids = list(wanted)
        latest: dict[str, str] = {}
        with self._lock:
            for start in range(0, len(ids), 500):
                chunk = ids[start : start + 500]
                rows = self._conn.execute(
                    "SELECT unit_id, content_hash, id FROM review_index "
                    f"WHERE unit_id IN ({','.join('?' * len(chunk))}) ORDER BY seq",
                    chunk,
                ).fetchall()
                for unit_id, content_hash, review_id in rows:
                    if wanted[unit_id] == content_hash:
                        latest[unit_id] = review_id
            found: dict[str, Review] = {}
            chosen = list(latest.values())
            for start in range(0, len(chosen), 500):
                chunk = chosen[start : start + 500]
                for (raw,) in self._conn.execute(
                    f"SELECT data FROM reviews WHERE id IN ({','.join('?' * len(chunk))})", chunk
                ):
                    review = Review.model_validate_json(raw)
                    found[review.unit_id] = review
        return found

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

    def usage_count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM usage").fetchone()[0]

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
