"""Cost accounting: what consulting, forming, and maintaining experience spend."""

import json
from types import SimpleNamespace

import pytest
from helpers import EMBEDDER, FakeEmbedder, env_check_lesson
from test_llm import FakeAnthropicClient

from agentexp import Cost, ExperienceLibrary
from agentexp.cost import meter
from agentexp.llm import LLMError, ScriptedLLM
from agentexp.llm.anthropic import AnthropicLLM
from agentexp.llm.base import complete
from agentexp.maintenance import Maintainer, MaintenancePolicy
from agentexp.model import Trajectory
from agentexp.utilization import Judge


class CountingLLM:
    """Reports tokens the way a provider does: ``last_usage`` after each call."""

    name = "counting"

    def __init__(self, replies, usage=(100, 20)):
        self.replies = list(replies)
        self.usage = usage
        self.last_usage = None

    def complete(self, prompt, *, system=None, max_tokens=None):
        if not self.replies:
            raise LLMError("no reply left")
        self.last_usage = self.usage
        return self.replies.pop(0)


def test_nested_meters_each_count_a_call():
    llm = CountingLLM(["a", "b"])
    with meter() as outer:
        complete(llm, "x")
        with meter() as inner:
            complete(llm, "y")
    assert outer.cost.llm_calls == 2 and outer.cost.input_tokens == 200
    assert inner.cost.llm_calls == 1 and inner.cost.output_tokens == 20
    assert outer.cost.seconds >= inner.cost.seconds


def test_calls_without_reported_usage_are_counted_as_unmetered():
    with meter() as m:
        complete(ScriptedLLM(["a"]), "x")
    assert m.cost.llm_calls == 1 and m.cost.unmetered_calls == 1 and m.cost.tokens == 0


def test_a_failed_call_is_counted_and_does_not_reuse_stale_usage():
    llm = CountingLLM(["a"])
    complete(llm, "first")  # leaves last_usage set
    with meter() as m, pytest.raises(LLMError):
        complete(llm, "second")
    assert m.cost.llm_calls == 1 and m.cost.unmetered_calls == 1 and m.cost.tokens == 0


def test_concurrent_calls_on_one_provider_each_report_their_own_usage():
    import threading

    from agentexp.llm.openai_compat import OpenAICompatLLM

    first_done, second_done = threading.Event(), threading.Event()

    def create(*, messages, **_):
        prompt = messages[-1]["content"]
        if prompt == "slow":  # finishes its call, then lets the fast one overwrite usage
            usage = SimpleNamespace(prompt_tokens=100, completion_tokens=1)
        else:
            first_done.wait(5)
            usage = SimpleNamespace(prompt_tokens=7, completion_tokens=1)
        message = SimpleNamespace(message=SimpleNamespace(content="ok"))
        return SimpleNamespace(choices=[message], usage=usage)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    llm = OpenAICompatLLM("m", client=client)
    costs = {}

    def slow():
        with meter() as m:
            llm.complete("slow")  # sets usage on this thread
            first_done.set()
            second_done.wait(5)  # the other thread's call completes in between
            from agentexp.cost import record_llm_call

            record_llm_call(llm, 0.0)
        costs["slow"] = m.cost

    def fast():
        with meter() as m:
            complete(llm, "fast")
        second_done.set()
        costs["fast"] = m.cost

    threads = [threading.Thread(target=slow), threading.Thread(target=fast)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert costs["slow"].input_tokens == 100 and costs["fast"].input_tokens == 7


def test_costs_add_field_by_field():
    total = Cost(llm_calls=1, input_tokens=5) + Cost(llm_calls=2, agent_runs=1)
    assert (total.llm_calls, total.input_tokens, total.agent_runs) == (3, 5, 1)


def test_anthropic_llm_reports_its_usage():
    client = FakeAnthropicClient()
    create = client._create

    def with_usage(**kwargs):
        response = create(**kwargs)
        response.usage = SimpleNamespace(input_tokens=42, output_tokens=7)
        return response

    client.beta = SimpleNamespace(messages=SimpleNamespace(create=with_usage))
    llm = AnthropicLLM(client=client)
    llm.complete("hi")
    assert llm.last_usage == (42, 7)


def test_a_consultation_records_what_it_spent(repair_trajectory):
    judge_reply = json.dumps({"selected": []})
    lib = ExperienceLibrary.open(
        ":memory:",
        embedder=FakeEmbedder(),
        selector_options={"judge": Judge(CountingLLM([judge_reply] * 3))},
    )
    lib.form(repair_trajectory)
    lib.maintain()
    g = lib.utilize("Make the failing tests pass", [])
    cost = lib.store.get_usage(g.usage_id).cost
    assert cost.embed_calls >= 1 and cost.embedded_texts >= 1
    assert cost.llm_calls == 1 and cost.input_tokens == 100


def test_the_library_keeps_a_ledger_across_reopening(tmp_path, repair_trajectory):
    path = tmp_path / "exp.db"
    with ExperienceLibrary.open(path, embedder=FakeEmbedder()) as lib:
        formed = lib.form(repair_trajectory)
        plan = lib.maintain()
        lib.utilize("Make the failing tests pass", [])
    assert formed.cost is not None and plan.cost.embed_calls >= 1  # admission indexes units
    with ExperienceLibrary.open(path, embedder=FakeEmbedder()) as lib:
        costs = lib.costs()
    assert costs["maintenance"].embed_calls == plan.cost.embed_calls
    assert costs["consultation"].embed_calls >= 1
    assert costs["formation"].seconds == pytest.approx(formed.cost.seconds)


def test_source_corrections_are_charged_to_maintenance(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:", embedder=FakeEmbedder())
    lib.form(repair_trajectory)
    lib.maintain()
    indexed = lib.costs()["maintenance"]
    assert lib.reindex() > 0  # re-embeds the admitted units' keys
    before = lib.costs()["maintenance"]
    assert before.embed_calls > indexed.embed_calls
    relabeled = lib.relabel(repair_trajectory.id, "failure", reason="audit")
    invalidated = lib.invalidate(repair_trajectory.id, "poisoned")
    assert relabeled.cost.seconds > 0 and invalidated.cost.seconds > 0
    spent = lib.costs()["maintenance"]
    assert spent.seconds == pytest.approx(
        before.seconds + relabeled.cost.seconds + invalidated.cost.seconds
    )


def test_agent_runs_for_checks_are_part_of_the_plan_cost(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    store.put_unit(env_check_lesson(repair_trajectory.id), operation="propose")

    def run(task, guidance):
        return Trajectory(task=task, outcome="success")

    policy = MaintenancePolicy(paired_tasks=["a", "b"], check_repeats=2)
    plan = Maintainer(store, EMBEDDER, policy=policy, runner=run).maintain(dry_run=True)
    assert plan.cost.agent_runs == 2 * 2 * 2  # tasks x repeats x arms


def test_a_scope_counts_every_report_from_threads_running_in_its_context():
    import contextvars
    from concurrent.futures import ThreadPoolExecutor

    from agentexp.cost import record_embedding

    def work():
        for _ in range(500):
            record_embedding(1, 0.0)

    with meter() as metered:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for future in [pool.submit(contextvars.copy_context().run, work) for _ in range(8)]:
                future.result()
        with ThreadPoolExecutor(max_workers=1) as pool:  # no copied context: not counted
            pool.submit(work).result()
    assert metered.cost.embed_calls == 4000 and metered.cost.embedded_texts == 4000


def test_a_failed_embedding_raises_llm_error_and_is_still_counted():
    from agentexp.llm.base import embed

    class Broken:
        name = "broken"

        def embed(self, texts):
            raise ConnectionError("provider unavailable")

    with meter() as metered, pytest.raises(LLMError, match="provider unavailable"):
        embed(Broken(), ["a"])
    assert metered.cost.embed_calls == 1
