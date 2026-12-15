"""Verify migrated copies against the source, and replay source-excluded transfer probes."""

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

from agentexp.model import ExperienceUnit
from agentexp.store.independent import MemberIndex
from agentexp.store.sqlite import SQLiteGraphStore


def audit(copy, original):
    result = {}
    with closing(sqlite3.connect(copy.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("ATTACH DATABASE ? AS old", (original.as_uri() + "?mode=ro",))
        if db.execute("PRAGMA main.quick_check").fetchall() != [("ok",)]:
            raise ValueError("quick check failed")
        if db.execute("PRAGMA main.foreign_key_check").fetchone():
            raise ValueError("orphaned memberships")
        for table in (
            "units",
            "reviews",
            "relations",
            "decision_points",
            "decision_members",
            "history",
            "trajectories",
            "experience_intents",
            "keys",
            "usage",
        ):
            result[table] = db.execute(f"SELECT count(*) FROM main.{table}").fetchone()[0]
            if db.execute(f"SELECT count(*) FROM old.{table}").fetchone()[0] != result[table]:
                raise ValueError(table)
        for table, key, field in (
            ("units", "id", "intent"),
            ("reviews", "id", "content_hash"),
            ("history", "seq", None),
            ("relations", "id", None),
            ("decision_points", "id", None),
            ("decision_members", "unit_id", None),
        ):

            def payload(prefix, field=field, table=table):
                col = "point_id" if table == "decision_members" else "data"
                return f"json_remove({prefix}.data,'$.{field}')" if field else f"{prefix}.{col}"

            # JSON values survive reserialization, including the original evidence arrays.
            cursor = db.execute(
                f"SELECT {payload('a')},{payload('b')} FROM main.{table} a "
                f"LEFT JOIN old.{table} b ON a.{key}=b.{key} "
                f"WHERE {payload('a')} IS NOT {payload('b')}"
            )
            for a, b in cursor:
                if not field or not b or json.loads(a) != json.loads(b):
                    raise ValueError(f"changed {table}")
        result["promoted_snapshots"] = db.execute(
            "SELECT count(*) FROM main.intent_at_upgrade h JOIN main.units u "
            "ON h.unit_id=u.id AND h.version=u.version "
            "WHERE u.status='admitted' AND json(h.data)=json_extract(u.data,'$.intent')"
        ).fetchone()[0]
        prior = {
            uid
            for uid, raw, hashes in db.execute(
                "SELECT u.id,u.data,group_concat(json_extract(r.data,'$.content_hash')) "
                "FROM old.reviews r JOIN old.units u ON r.unit_id=u.id GROUP BY r.unit_id"
            )
            if ExperienceUnit.model_validate_json(raw).content_hash() in (hashes or "").split(",")
        }
        result["missing_nodes"] = db.execute(
            "SELECT count(*) FROM main.units u LEFT JOIN main.decision_members m "
            "ON u.id=m.unit_id WHERE u.status='admitted' AND m.point_id IS NULL"
        ).fetchone()[0]
    with closing(SQLiteGraphStore(copy)) as store:
        store._sync_unit_index()
        current = {
            r[0]
            for r in store._conn.execute(
                "SELECT u.id FROM unit_index u WHERE EXISTS (SELECT 1 FROM review_index r "
                "WHERE u.id=r.unit_id AND r.content_hash=u.content_hash)"
            )
        }
        if current != prior:
            raise ValueError("review validity changed")
        result["current_reviews"] = len(current)
    return result


def transfer(path, cases):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        index = MemberIndex(db, 1024, 0)
        sources = defaultdict(list)
        for uid, source in db.execute("SELECT id,json_extract(data,'$.source') FROM units"):
            if uid in index.codes:
                sources[source].append(index.codes[uid])
        vectors = defaultdict(list)
        for seq, case in enumerate(cases):
            uid = case["ref"]
            table = "experience_intents" if case["field"] == "intent" else "keys"
            where = "" if table == "experience_intents" else " AND kind='condition'"
            blob = db.execute(
                f"SELECT vector FROM {table} WHERE unit_id=?" + where, (uid,)
            ).fetchone()[0]
            source = db.execute(
                "SELECT json_extract(data,'$.source') FROM units WHERE id=?", (uid,)
            ).fetchone()[0]
            vectors[seq // 32].append((case, source, np.frombuffer(blob, dtype=np.float32)))
        for batch in vectors.values():
            q = np.stack([v for _, _, v in batch])
            q /= np.linalg.norm(q, axis=1)[:, None]
            members = q @ index.matrix.T
            labels = q @ index.goals.T
            for (case, source, _), direct, label in zip(batch, members, labels, strict=True):
                target = index.parent[index.codes[case["ref"]]]
                if index.pids[target] != case["node"]:
                    raise ValueError("node drift")
                direct[sources[source]] = -np.inf
                scores = np.full_like(label, -np.inf)
                np.maximum.at(scores, index.parent, direct)
                label[~np.isfinite(scores)] = -np.inf
                if not np.isfinite(scores[target]):
                    raise ValueError("missing cross-document evidence")
                out = {"ref": case["ref"], "field": case["field"]}
                for arm, score in (
                    ("label", label),
                    ("fields", scores),
                    ("nodes", 0.85 * scores + 0.15 * label),
                ):
                    out[arm] = int(
                        1 + (score > score[target]).sum() + (score[:target] == score[target]).sum()
                    )
                yield out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("copies", type=Path)
    ap.add_argument("originals", type=Path)
    ap.add_argument("cases", type=Path, nargs="?", help="Optional transfer probes directory")
    args = ap.parse_args()
    for name in ("acl2026", "emnlp2026", "acl2025"):
        path = args.copies.resolve() / (name + ".db")
        if args.cases and name != "acl2025":
            with (args.cases / f"{name}-transfer.csv").open(encoding="utf-8-sig") as f:
                cases = list(csv.DictReader(f))
            rows = list(transfer(path, cases))
            with path.with_suffix(".transfer.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)
        stats = audit(path, args.originals.resolve() / path.name)
        path.with_suffix(".audit.json").write_text(json.dumps(stats))
        print(name, stats, flush=True)
