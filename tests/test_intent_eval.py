"""Guard the offline benchmark against drift and accidentally incomplete comparisons."""

import json
import runpy
from collections import Counter
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "examples" / "intent_eval"


def test_frozen_questions_and_split(tmp_path):
    script = runpy.run_path(str(SCRIPTS / "answers.py"))
    tasks = script["tasks"]
    holdout = tasks(tmp_path, None)
    dev = tasks(tmp_path, script["FIXTURES"])
    assert len(dev) == len({c["id"] for c in dev}) == 116
    assert len(holdout) == len({c["task"] for c in holdout}) == 120
    assert not {c["task"] for c in dev}.intersection(c["task"] for c in holdout)
    assert Counter(c["library"] for c in holdout) == dict(acl2025=40, acl2026=40, emnlp2026=40)
    assert Counter(c["kind"] for c in holdout) == {i: 30 for i in range(4)}
    assert sum(len(c["checkpoints"]) for c in holdout) == 480
    (tmp_path / "frozen.json").write_text("[]")
    (tmp_path / "frozen.sha256").write_text("bad")
    with pytest.raises(ValueError, match="holdout changed"):
        tasks(tmp_path, None)


def test_incomplete_or_duplicate_replay_cannot_pass(tmp_path):
    report = runpy.run_path(str(SCRIPTS / "report.py"))["report"]
    assert not report(tmp_path)["gate"]["passed"]
    row = "nodes,unit,0,0,2,1,1,2,1.0\n"
    (tmp_path / "acl2026-replay.csv").write_text(
        "arm,level,group,form,targets,top5,top10,pool,rr\n" + row * 2
    )
    with pytest.raises(ValueError, match="duplicate"):
        report(tmp_path)


def test_partial_blind_scores_are_diagnostic_only(tmp_path):
    report = runpy.run_path(str(SCRIPTS / "report.py"))["report"]
    folder = tmp_path / "holdout-run"
    output = folder / "q"
    output.mkdir(parents=True)
    case = dict(id="q", pair="topic", library="acl2026", checkpoints=["one"], violations=[])
    cases = [case, dict(case, id="unfinished")]
    (folder / "manifest.json").write_text(json.dumps(dict(arms="ABF", cases=cases)))
    cost = dict(seconds=1, input_tokens=1, output_tokens=1, llm_calls=1, unmetered_calls=0)
    grades = {}
    for arm in "ABF":
        (output / f"{arm}.json").write_text(json.dumps(dict(cost=cost, query={}, supplied=[])))
        grades[arm] = dict(checks=[arm != "B"], violations=[], serious_error=False)
    (output / "grades.json").write_text(json.dumps(grades))
    result = report(tmp_path)
    assert result["holdout-run"]["overall"]["F-B"]["lower"] == 1
    assert not result["gate"]["criteria"]["complete"]
    assert not result["gate"]["passed"]
