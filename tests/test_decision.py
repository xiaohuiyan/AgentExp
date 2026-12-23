"""Bailian System One integration, including the HTTP contract, without network calls."""

import io
import json
import urllib.error

import pytest

from agentexp.cost import meter
from agentexp.llm.aliyun import BailianDecisionModel
from agentexp.llm.base import ScriptedLLM, watch_calls
from agentexp.model import Conditions, ExperienceUnit, Lesson
from agentexp.settings import Settings, SettingsError, load_keys, open_library_for_settings
from agentexp.utilization import Context, Query
from agentexp.utilization.decision import DecisionJudge
from agentexp.utilization.selection import JudgeError, Selected


def candidate(i):
    unit = ExperienceUnit(
        id=f"unit{i}", goal=f"goal{i}", guidance=Lesson(text=f"advice{i}"),
        conditions=Conditions(when="under test"),
    )
    return Selected(unit=unit, score=1, source="match", checks=[], open_checks=[], utility=0.5)


def response(answers):
    return io.BytesIO(json.dumps({"answers": answers, "usage": {"input_tokens": 37}}).encode())


def choice(label, confidence):
    return {"type": "choice", "choice": label, "confidence": confidence}


def test_system_one_selects_and_meters_across_batches(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    config = {
        "AGENTEXP_DECISION_MODEL": "decision-model", "DASHSCOPE_API_KEY": "secret",
        "DASHSCOPE_REGION": "cn-beijing", "DASHSCOPE_WORKSPACE_ID": "test-ws",
        "AGENTEXP_DECISION_MIN_CONFIDENCE": "0.7",
    }
    for key in config:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DASHSCOPE_REGION", "ap-southeast-1")
    env.write_text("".join(f"{k}={v}\n" for k, v in config.items()))
    load_keys(env)
    calls = []

    def send(req, timeout):
        assert req.full_url == (
            "https://test-ws.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1/systemone"
        )
        assert req.get_header("Authorization") == "Bearer secret"
        body = json.loads(req.data)
        assert body["model"] == "decision-model"
        assert body["state"]["task"] == "request"
        questions = body["questions"]
        calls.append(len(questions))
        for ref, question in questions.items():
            assert question["type"] == "choice"
            assert set(question["criteria"]) == {"P1", "P2", "skip"}
            assert f"goal{ref[1:]}" in question["instructions"]
        choices = {"E1": ("P1", 0.69), "E2": ("P2", 0.8), "E17": ("P1", 0.97)}
        return response({k: choice(*choices.get(k, ("skip", 1))) for k in reversed(questions)})

    monkeypatch.setattr("urllib.request.urlopen", send)
    answer = ScriptedLLM([])
    lib = open_library_for_settings(":memory:", Settings(embedder_provider="bm25"), answer)
    try:
        judge = lib.selector_options["judge"]
        assert isinstance(judge, DecisionJudge)
        seen = []
        with meter() as costs, watch_calls(seen.append):
            out = judge.judge(
                [candidate(i) for i in range(1, 18)],
                Query(task="request", points=["first", "second"]), Context(),
            )
        assert calls == [16, 1]
        assert [(s.unit.id, s.point) for s in out.items] == [("unit17", 0), ("unit2", 1)]
        assert out.points == ["first", "second"] and not answer.calls
        assert costs.cost.llm_calls == 2 and costs.cost.input_tokens == 74
        assert costs.cost.output_tokens == 0 and costs.cost.unmetered_calls == 0
        assert seen and all(c.model == "aliyun:decision-model" for c in seen)
        assert "secret" not in repr(seen)
    finally:
        lib.close()


def test_system_one_unplanned_selection_and_limit(monkeypatch):
    def send(req, timeout):
        assert set(json.loads(req.data)["questions"]["E1"]["criteria"]) == {"use", "skip"}
        return response({"E1": choice("use", 0.61), "E2": choice("use", 0.92)})

    monkeypatch.setattr("urllib.request.urlopen", send)
    model = BailianDecisionModel("ws", "cn-beijing", "key")
    judge = DecisionJudge(model, limit=1, min_confidence=0.5)
    out = judge.judge([candidate(1), candidate(2)], Query(task="test"), Context())
    assert [s.unit.id for s in out.items] == ["unit2"] and out.items[0].point is None


@pytest.mark.parametrize("invalid", [{}, {"E1": choice("P9", 1)}, {"E1": choice("use", 1.1)}])
def test_decision_invalid_results_never_supply_unchecked_candidates(monkeypatch, invalid):
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout: response(invalid))
    model = BailianDecisionModel("ws", "cn-beijing", "key")
    judge = DecisionJudge(model, limit=4, min_confidence=0.5)
    with pytest.raises(JudgeError):
        judge.judge([candidate(1)], Query(task="test"), Context())


def test_error_in_second_batch_discards_first_batch(monkeypatch):
    def send(req, timeout):
        questions = json.loads(req.data)["questions"]
        if "E17" in questions:
            raise urllib.error.HTTPError(req.full_url, 429, "secret", {}, None)
        return response({k: choice("use", 1) for k in questions})

    monkeypatch.setattr("urllib.request.urlopen", send)
    model = BailianDecisionModel("ws", "cn-beijing", "key")
    judge = DecisionJudge(model, limit=4, min_confidence=0.5)
    with pytest.raises(JudgeError, match="HTTP 429") as error:
        judge.judge([candidate(i) for i in range(17)], Query(task="test"), Context())
    assert "secret" not in str(error.value)


def test_decision_configuration_is_checked_only_for_active_judge(monkeypatch, caplog):
    monkeypatch.setenv("AGENTEXP_DECISION_MODEL", "decision-model")
    monkeypatch.setenv("DASHSCOPE_WORKSPACE_ID", "")
    llm = ScriptedLLM([])
    lib = open_library_for_settings(":memory:", Settings(), llm)
    assert lib.selector_options["judge"].llm is llm
    assert "DASHSCOPE_WORKSPACE_ID" in caplog.text
    lib.close()
    monkeypatch.setenv("DASHSCOPE_WORKSPACE_ID", "invalid.host")
    with pytest.raises(SettingsError, match="DASHSCOPE_WORKSPACE_ID"):
        open_library_for_settings(":memory:", Settings(), llm)
    lib = open_library_for_settings(":memory:", Settings(judge_selection=False), llm)
    assert lib.selector_options["judge"] is None
    lib.close()
    monkeypatch.setenv("AGENTEXP_DECISION_MODEL", "")
    lib = open_library_for_settings(":memory:", Settings(), llm)
    assert lib.selector_options["judge"].llm is llm
    lib.close()
