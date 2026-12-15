"""Compute paired, topic-clustered confidence intervals. Incomplete evidence fails closed."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text("utf8"))


def interval(rows, arm, base, *, tie_empty=False):
    groups = defaultdict(list)
    for r in rows:
        diff = r[arm]["score"] - r[base]["score"]
        groups[r["pair"]].append(0.0 if tie_empty and not r[arm]["supplied"] else diff)
    sums = np.array([sum(v) for v in groups.values()])
    sizes = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(20261215)
    samples = rng.integers(0, len(sizes), size=(10000, len(sizes)))
    diffs = sums[samples].sum(axis=1) / sizes[samples].sum(axis=1)
    low, high = np.quantile(diffs, [0.025, 0.975])
    return dict(mean=float(sums.sum() / sizes.sum()), lower=float(low), upper=float(high))


def stats(rows, arms):
    summary = {"n": len(rows)}
    if not rows:
        return summary
    for arm in arms:
        part = [r[arm] for r in rows]
        costs = [x["cost"] for x in part]
        p50, p95 = np.percentile([c["seconds"] for c in costs], [50, 95])
        summary[arm] = dict(
            hit=sum(sum(x["checks"]) for x in part),
            total=sum(len(x["checks"]) for x in part),
            score=float(np.mean([x["score"] for x in part])),
            violations=sum(sum(x["violations"]) for x in part),
            serious=sum(x["serious_error"] for x in part),
            tokens=sum(c["input_tokens"] + c["output_tokens"] for c in costs),
            p50=float(p50),
            p95=float(p95),
            max_calls=max(c["llm_calls"] for c in costs),
            unmetered=sum(c["unmetered_calls"] for c in costs),
        )
        if arms == "AFG":
            summary[arm]["sizes"] = dict(Counter(x["supplied"] for x in part))
            summary[arm]["mean_size"] = sum(x["supplied"] for x in part) / len(part)
    target, controls = ("G", "AF") if arms == "AFG" else ("F", "AB")
    for base in controls:
        delta = interval(rows, target, base)
        if target == "G":
            diffs = [r[target]["score"] - r[base]["score"] for r in rows]
            delta.update(
                wins=sum(d > 0 for d in diffs),
                ties=diffs.count(0),
                losses=sum(d < 0 for d in diffs),
                gained=sum(
                    a and not b
                    for r in rows
                    for a, b in zip(r[target]["checks"], r[base]["checks"], strict=True)
                ),
                lost=sum(
                    b and not a
                    for r in rows
                    for a, b in zip(r[target]["checks"], r[base]["checks"], strict=True)
                ),
            )
        summary[target + "-" + base] = delta
        summary["new_errors_vs_" + base] = [
            r["id"] for r in rows if r[target]["serious_error"] and not r[base]["serious_error"]
        ]
    return summary


def answers(folder):
    manifest = read(folder / "manifest.json")
    cases = manifest["cases"]
    arms = manifest["arms"]
    rows = []
    seen = defaultdict(int)
    for c in cases:
        path = folder / c["id"]
        seen[c["library"]] += 1
        if not (path / "grades.json").exists():
            continue
        row = dict(
            id=c["id"],
            pair=c["pair"],
            library=c["library"],
            kind=c.get("kind"),
            cold=seen[c["library"]] <= 4,
        )
        marks = read(path / "grades.json")
        shared = read(path / "plan.json") if arms == "AFG" else None
        pool = None
        for arm in arms:
            data = read(path / (arm + ".json"))
            g = marks[arm]
            if len(g["checks"]) != len(c["checkpoints"]) or len(g["violations"]) != len(
                c["violations"]
            ):
                raise ValueError("invalid grades")
            plan = data["query"].get("plan") or {}
            if shared and (
                bool(data["supplied"]) != bool(data["chars"])
                or (arm == "A" and (data["query"] or data["supplied"] or data["candidates"]))
            ):
                raise ValueError("unexpected evidence packet")
            if shared and arm != "A":
                if pool is None:
                    pool = data["candidates"]
                if (
                    data["candidates"] != pool
                    or plan != shared["plan"]
                    or data["query"]["task"] != c["task"]
                ):
                    raise ValueError("unpaired retrieval")
                for field in (
                    "input_tokens",
                    "output_tokens",
                    "llm_calls",
                    "seconds",
                    "unmetered_calls",
                ):
                    data["cost"][field] += shared["cost"][field]
            row[arm] = dict(
                **g,
                score=sum(g["checks"]) / len(g["checks"]),
                cost=data["cost"],
                plan=plan.get("reason", "none"),
                supplied=len(data["supplied"]),
            )
        rows.append(row)
    result = dict(
        overall=stats(rows, arms),
        expected=len(cases),
        arms=arms,
        cold=stats([r for r in rows if r["cold"]], arms),
        warm=stats([r for r in rows if not r["cold"]], arms),
        libraries={lid: stats([r for r in rows if r["library"] == lid], arms) for lid in seen},
        scenarios={str(i): stats([r for r in rows if r["kind"] == i], arms) for i in range(4)}
        if any(r["kind"] is not None for r in rows)
        else {},
        plans=dict(Counter(r["F"]["plan"] for r in rows)),
        empty_packets={a: sum(r[a]["supplied"] == 0 for r in rows) for a in arms if a != "A"},
    )
    if arms == "AFG":
        # Secondary sensitivity analysis only. Two independently sampled answers
        # to the identical prompt have zero expected difference on abstentions.
        if rows:
            result["tie_empty_sensitivity"] = interval(rows, "G", "A", tie_empty=True)
        result["by_supply"] = {
            label: stats([r for r in rows if bool(r["G"]["supplied"]) == supplied], arms)
            for label, supplied in (("empty", False), ("used", True))
        }
    return result


def dynamic_report(root):
    folder = root / "dynamic-run"
    manifest = read(folder / "manifest.json")
    if manifest["arms"] != "AFG" or len({c["id"] for c in manifest["cases"]}) != 120:
        raise ValueError("expected 120 independent AFG comparisons")
    frozen = root / "frozen.json"
    if not frozen.exists():
        frozen = Path(__file__).resolve().parents[2] / "testsets/intent_retrieval/frozen.json"
    if read(frozen) != manifest["cases"]:
        raise ValueError("changed holdout")
    summary = answers(folder)
    result = summary["overall"]
    summary["complete"] = result["n"] == summary["expected"] == 120 and all(
        summary["libraries"].get(lib, {}).get("n") == 40
        for lib in ("acl2025", "acl2026", "emnlp2026")
    )
    summary["improved_vs_no_experience"] = summary["complete"] and result["G-A"]["lower"] > 0
    (root / "dynamic-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary


def retrieval(root):
    result = {}
    replay = []
    seen = set()
    targets = {}
    for path in sorted(root.glob("*-replay.csv")):
        library = path.name.split("-")[0]
        if library not in {"acl2026", "emnlp2026"}:
            continue
        with path.open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                key = (library, row["level"], int(row["group"]), int(row["form"]))
                if (key, row["arm"]) in seen or not (0 <= key[2] < 160 and key[3] in (0, 1)):
                    raise ValueError("duplicate or unexpected replay query")
                seen.add((key, row["arm"]))
                if targets.setdefault(key, row["targets"]) != row["targets"]:
                    raise ValueError("replay target count mismatch")
                replay.append(row)
    for arm in ("fields", "nodes", "default"):
        for level in ("unit", "node"):
            group = [x for x in replay if x["arm"] == arm and x["level"] == level]
            if group:
                totals = {
                    k: sum(int(x[k]) for x in group) for k in ("top5", "top10", "pool", "targets")
                }
                result[f"{arm}-{level}"] = dict(
                    **totals,
                    n=len(group),
                    r10=totals["top10"] / totals["targets"],
                    mrr=float(np.mean([float(x["rr"]) for x in group])),
                )
    transfer = []
    for library in ("acl2026", "emnlp2026"):
        path = root / (library + ".transfer.csv")
        if path.exists():
            with path.open(encoding="utf8") as f:
                part = list(csv.DictReader(f))
                if Counter(x["field"] for x in part) != {"intent": 512, "condition": 512}:
                    raise ValueError("unexpected transfer probe counts")
                transfer.extend(part)
    for field in ("condition", "intent"):
        group = [r for r in transfer if r["field"] == field]
        result["transfer-" + field] = dict(
            n=len(group),
            **{arm: sum(int(x[arm]) <= 10 for x in group) for arm in ("fields", "label", "nodes")},
        )
    return result


def gate(summary):
    holdout = summary.get("holdout-run", {})
    final = holdout.get("overall", {})
    tests = {
        "all_copies": len(summary["audited"]) == 3,
        "dev_complete": summary.get("dev-full", {}).get("overall", {}).get("n") == 116
        and summary.get("dev-full", {}).get("arms") == "ABCDEF",
        "complete": final.get("n", 0) == holdout.get("expected", -1) >= 120
        and all(
            holdout["libraries"].get(k, {}).get("n", 0) >= 40
            for k in ("acl2025", "acl2026", "emnlp2026")
        ),
    }
    r = summary["retrieval"]
    tests["transfer_complete"] = all(
        r.get("transfer-" + field, {}).get("n") == 1024 for field in ("condition", "intent")
    )
    for level in ("node", "unit"):
        a, b = r.get(f"default-{level}", {}), r.get(f"nodes-{level}", {})
        tests[level] = bool(
            a
            and b
            and a["n"] == b["n"] == r.get(f"fields-{level}", {}).get("n") == 640
            and b["r10"] >= a["r10"] - 0.01
        )
    if final.get("n", 0):
        warm = holdout["warm"]
        tests["warm_latency"] = bool(
            warm["n"] and all(warm["F"][k] <= warm["B"][k] for k in ("p50", "p95"))
        )
        tests.update(
            improvement=final["F-B"]["lower"] > 0,
            noninferiority=final["F-A"]["lower"] >= -0.01,
            errors=not final["new_errors_vs_A"] and not final["new_errors_vs_B"],
            violations=final["F"]["violations"] <= min(final[b]["violations"] for b in "AB"),
            calls=final["F"]["max_calls"] <= 2,
            metered=not any(final[b]["unmetered"] for b in "ABF"),
            **{k: final["F"][k] <= final["B"][k] for k in ("tokens", "p50", "p95")},
        )
    return dict(passed=all(tests.values()), criteria=tests)


def report(root):
    summary = {"retrieval": retrieval(root), "audited": []}
    for name in ("acl2025", "acl2026", "emnlp2026"):
        path = root / (name + ".audit.json")
        if not path.exists():
            continue
        audit = read(path)
        repeat = read(root / (name + ".repeat.json"))
        if (
            repeat["schema_version"] == "11"
            and not repeat["failures"]
            and not repeat["counts"].get("promoted")
            and not audit["missing_nodes"]
            and audit["experience_intents"]
            == audit.get("promoted_snapshots")
            == audit["decision_members"]
            == repeat["counts"]["admitted"]
        ):
            summary["audited"].append(name)
    for name in ("dev-full", "holdout-run"):
        if (root / name / "manifest.json").exists():
            summary[name] = answers(root / name)
    summary["gate"] = gate(summary)
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--dynamic", action="store_true")
    args = ap.parse_args()
    if args.dynamic:
        print(json.dumps(dynamic_report(args.root)["overall"]))
    else:
        print(json.dumps(report(args.root)["gate"]))
