"""Explicit, restartable promotion of verified v10 projections on a library copy."""

import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

from agentexp.model import ExperienceUnit, IntentProfile
from agentexp.store.sqlite import _INTENT_HISTORY, SCHEMA_VERSION


def upgrade(path: Path, *, apply: bool = False, model: str | None = None) -> dict:
    uri = path.resolve().as_uri() + ("?mode=rw" if apply else "?mode=ro")
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        meta = dict(
            db.execute("SELECT key,value FROM meta WHERE key IN ('embedder','schema_version')")
        )
        if meta.get("schema_version") not in ("10", SCHEMA_VERSION):
            raise ValueError("expected v10 or v11")
        if model and model != meta.get("embedder"):
            raise ValueError("embedder mismatch")
        if db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("orphan records")
        width = db.execute(
            "SELECT length(vector) FROM keys WHERE vector IS NOT NULL AND kind='guidance' LIMIT 1"
        ).fetchone()
        if apply:
            db.execute(_INTENT_HISTORY)
        counts = Counter()
        problems = {}
        last = 0
        while True:
            with db:
                if apply:
                    db.execute("BEGIN IMMEDIATE")
                rows = db.execute(
                    "SELECT u.rowid,u.id,u.data,i.data,i.vector,f.unit_id FROM units u "
                    "LEFT JOIN experience_intents i ON i.unit_id=u.id "
                    "LEFT JOIN intent_fts f ON f.rowid=i.seq "
                    "WHERE u.rowid>? ORDER BY u.rowid LIMIT 500",
                    (last,),
                ).fetchall()
                if not rows:
                    break
                last = rows[-1][0]
                for _, uid, raw, projected, blob, posting in rows:
                    try:
                        u = ExperienceUnit.model_validate_json(raw)
                        profile = (
                            IntentProfile.model_validate_json(projected) if projected else None
                        )
                    except ValueError:
                        counts["malformed"] += 1
                        problems[uid] = "malformed"
                        continue
                    active = u.status == "admitted"
                    counts[u.status] += 1
                    reason = None
                    if not active:
                        if not u.intent:
                            counts["inactive_pending"] += 1
                        if profile:
                            reason = "inactive_projection"
                    elif not profile or posting != uid:
                        reason = "missing_projection"
                    elif u.intent and profile != u.intent:
                        reason = "diverged"
                    elif not u.intent and (
                        profile.version != 2 or profile.source_hash != IntentProfile.fingerprint(u)
                    ):
                        reason = "stale"
                    elif meta.get("embedder") != "bm25" and (
                        not width
                        or not blob
                        or len(blob) != width[0]
                        or len(blob) % 4
                        or not np.isfinite(v := np.frombuffer(blob, dtype=np.float32)).all()
                        or not v.any()
                    ):
                        reason = "invalid_vector"
                    if reason:
                        counts[reason] += 1
                        problems[uid] = reason
                        continue
                    if not active:
                        continue
                    counts["verified"] += 1
                    if u.intent:
                        continue
                    counts["promotable"] += 1
                    if not apply:
                        continue
                    # Preserve serialized evidence, historical snapshots, IDs and versions.
                    old = u.content_hash()
                    u.intent = profile
                    new = u.content_hash()
                    db.execute(
                        "INSERT OR IGNORE INTO intent_at_upgrade(unit_id,version,data) "
                        "VALUES (?,?,?)",
                        (uid, u.version, projected),
                    )
                    db.execute(
                        "UPDATE units SET data=json_set(data,'$.intent',json(?)) WHERE id=?",
                        (projected, uid),
                    )
                    db.execute(
                        "UPDATE reviews SET data=json_set(data,'$.content_hash',?) "
                        "WHERE unit_id=? AND json_extract(data,'$.content_hash')=?",
                        (new, uid, old),
                    )
                    db.execute(
                        "UPDATE review_index SET content_hash=? WHERE unit_id=? AND content_hash=?",
                        (new, uid, old),
                    )
                    counts["promoted"] += 1
        if apply and not problems:
            with db:
                db.execute(
                    "UPDATE meta SET value=? WHERE key='schema_version' AND value<>?",
                    (SCHEMA_VERSION, SCHEMA_VERSION),
                )
                db.execute("INSERT OR IGNORE INTO meta VALUES ('intent_layout','v2')")
        return {**meta, "apply": apply, "counts": dict(counts), "failures": problems}
