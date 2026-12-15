"""Replay frozen retrieval queries with recorded embeddings, without provider calls."""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from agentexp import ExperienceLibrary
from agentexp.store.sqlite import SQLiteGraphStore, recorded_embedder


class Recorded:
    def __init__(self, model):
        self.name = model
        self.vectors = {}

    def embed(self, texts):
        return [self.vectors[t] for t in texts]


def metrics(ranking, targets):
    hits = [ranking.index(t) + 1 for t in set(targets) if t in ranking]
    return dict(
        targets=len(set(targets)),
        top5=sum(i <= 5 for i in hits),
        top10=sum(i <= 10 for i in hits),
        pool=len(hits),
        rr=1 / min(hits) if hits else 0,
    )


def run(root, frozen, name, baseline=False):
    db = root / (name + ".db")
    encoder = Recorded(recorded_embedder(db))
    cases = json.loads((frozen / name / "expanded.json").read_text("utf8"))
    rows = []
    arms = {"default": 0} if baseline else {"fields": 0, "nodes": 0.15}
    suffix = "default-replay" if baseline else "replay"
    with ExperienceLibrary(
        SQLiteGraphStore(db, cache_vectors=True),
        embedder=encoder,
        intent_first=not baseline,
        register_mechanism=False,
        retriever_options={"pool_size": 60, "search_budget": 60},
    ) as lib:
        for group, case in enumerate(cases):
            for form, task in enumerate(case["queries"]):
                i = group * 2 + form
                data = json.loads((frozen / name / "search" / f"{i:03}.json").read_text("utf8"))
                if data["q"] != task:
                    raise ValueError(f"query mismatch at {i}")
                encoder.vectors[task] = data["vector"]
                for arm, weight in arms.items():
                    lib.retriever_options.update(node_weight=weight, expand_nodes=bool(weight))
                    start = time.perf_counter()
                    hits = lib.search(task, limit=60)
                    nodes = [p.id for p, _ in lib.member_points(hits)]
                    elapsed = time.perf_counter() - start
                    for level, ranking, labels in (
                        ("node", nodes, case["nodes"]),
                        ("unit", [c.unit.id for c in hits], case["ids"]),
                    ):
                        rows.append(
                            dict(
                                arm=arm,
                                level=level,
                                group=group,
                                form=form,
                                seconds=elapsed,
                                **metrics(ranking, labels),
                            )
                        )
            if group % 40 == 0:
                print(name, group, flush=True)
    with (root / f"{name}-{suffix}.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for arm in arms:
        for level in ("node", "unit"):
            part = [r for r in rows if r["arm"] == arm and r["level"] == level]
            print(
                name,
                arm,
                level,
                {k: sum(r[k] for r in part) for k in ("targets", "top5", "top10", "pool")},
                statistics.mean(r["rr"] for r in part),
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("copies", type=Path)
    ap.add_argument("frozen", type=Path)
    ap.add_argument("--baseline", action="store_true")
    args = ap.parse_args()
    for name in ("acl2026", "emnlp2026"):
        run(args.copies, args.frozen, name, args.baseline)
