import json

import pytest
from helpers import EMBEDDER, admit, env_check_lesson, install_procedure

from agentexp import ExperienceLibrary
from agentexp.llm import ScriptedLLM
from agentexp.maintenance import MaintenancePolicy
from agentexp.model import (
    Condition,
    Conditions,
    ExperienceUnit,
    Lesson,
    Procedure,
    Relation,
    Reliability,
    Step,
    UsageEvent,
)
from agentexp.organization import index_unit
from agentexp.store import SQLiteGraphStore
from agentexp.utilization import (
    AnyTrigger,
    ApplicabilityChecker,
    BeforeIrreversibleTrigger,
    Context,
    DirectUse,
    ErrorTrigger,
    GuidanceSpecialization,
    Judge,
    LoopTrigger,
    ManualTrigger,
    Query,
    Retriever,
    Selector,
    TaskStartTrigger,
    TriggerState,
    adapter_from_name,
    utility,
)
from agentexp.utilization.selection import gain_weight

IMPORT_QUERY = Query(
    task="Make the failing tests of the inventory service pass",
    symptoms=["ModuleNotFoundError: No module named 'yaml'"],
)


def lesson(text: str, when: str, **kw) -> ExperienceUnit:
    return ExperienceUnit(guidance=Lesson(text=text), conditions=Conditions(when=when), **kw)


# --- triggering -------------------------------------------------------------------------------


def test_task_start_and_error_triggers():
    start = TriggerState(task="t")
    after_error = TriggerState(task="t", history=[Step(action="pytest", error="ImportError: x")])
    after_ok = TriggerState(task="t", history=[Step(action="pytest", observation="ok")])
    assert TaskStartTrigger().decide(start).consult
    assert not TaskStartTrigger().decide(after_ok).consult
    assert ErrorTrigger().decide(after_error).consult
    assert not ErrorTrigger().decide(after_ok).consult


def test_before_irreversible_trigger_fires_ahead_of_destructive_actions():
    trigger = BeforeIrreversibleTrigger()
    assert trigger.decide(TriggerState(task="t", next_action="rm -rf build/")).consult
    assert trigger.decide(TriggerState(task="t", next_action="git push --force")).consult
    assert not trigger.decide(TriggerState(task="t", next_action="ls build/")).consult


def test_any_trigger_reports_which_trigger_fired():
    trigger = AnyTrigger(ErrorTrigger(), ManualTrigger())
    decision = trigger.decide(TriggerState(task="t", history=[Step(action="a")], explicit=True))
    assert decision.consult and "manual" in decision.reason
    assert not trigger.decide(TriggerState(task="t", history=[Step(action="a")])).consult


def test_query_from_history_keeps_the_observed_symptom():
    history = [
        Step(
            action="pytest", observation="...", error="ModuleNotFoundError: No module named 'yaml'"
        )
    ]
    q = Query.from_history("Fix the tests", history)
    assert q.symptoms == ["ModuleNotFoundError: No module named 'yaml'"]
    assert "ModuleNotFoundError" in q.text()


# --- retrieval --------------------------------------------------------------------------------


def test_retrieval_matches_symptoms_and_skips_unadmitted_units(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    check = admit(store, env_check_lesson(repair_trajectory.id))
    candidate = env_check_lesson(repair_trajectory.id)  # never admitted
    store.put_unit(candidate)
    admit(store, lesson("Pin the flask version.", "deploying a flask app"))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    ids = [c.unit.id for c in pool]
    assert ids[0] == check.id
    assert candidate.id not in ids


def test_retrieval_expands_along_fixed_by(store):
    failure = admit(store, lesson("Running pytest failed.", "ModuleNotFoundError at import"))
    fix = admit(store, lesson("Install the declared package.", "a confirmed missing package"))
    store.add_relation(Relation(type="fixed_by", src=failure.id, dst=fix.id, check="observed"))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    by_id = {c.unit.id: c for c in pool}
    assert by_id[fix.id].source == f"via fixed_by from {failure.id}"
    no_expand = Retriever(store, EMBEDDER, expand_types=()).retrieve(IMPORT_QUERY)
    assert fix.id not in {c.unit.id for c in no_expand}


def test_retrieval_returns_nothing_for_an_unrelated_request(store):
    admit(store, lesson("Pin the flask version.", "deploying a flask app"))
    assert Retriever(store, None).retrieve(Query(task="translate a poem into French")) == []


def test_hybrid_retrieval_prefers_semantic_vector_match_over_lexical_only_noise(store):
    from agentexp.store import IndexKey

    surface = ExperienceUnit(
        guidance=Lesson(text="Measure batch latency across hardware."),
        conditions=Conditions(when="general QA system benchmark"),
        status="admitted",
    )
    semantic = ExperienceUnit(
        guidance=Lesson(text="Delegate temporal constraints to a symbolic solver."),
        conditions=Conditions(when="temporal reasoning in QA"),
        status="admitted",
    )
    store.put_unit(surface)
    store.put_unit(semantic)
    # ``surface`` matches lexical words ("qa", "system") but is orthogonal in vector space;
    # ``semantic`` uses disjoint wording ("temporal") yet aligns strongly in vector space.
    store.put_keys(surface.id, [IndexKey(kind="condition", text="qa system", vector=[0.0, 1.0])])
    store.put_keys(
        semantic.id, [IndexKey(kind="guidance", text="temporal solver", vector=[0.95, 0.05])]
    )

    class FixedQueryEmbedder:
        name = "fixed"

        def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]

    pool = Retriever(store, FixedQueryEmbedder()).retrieve(Query(task="qa system time bug"))
    assert [c.unit.id for c in pool[:2]] == [semantic.id, surface.id]


# --- selection --------------------------------------------------------------------------------


def test_applicability_checker_resolves_keyed_conditions():
    unit = ExperienceUnit(
        guidance=Lesson(text="x"),
        conditions=Conditions(
            when="y",
            items=[
                Condition(kind="tool", statement="pip", key="tool:pip"),
                Condition(kind="permission", statement="write", key="permission:write_env"),
                Condition(kind="environment", statement="ci", key="fact:in_ci"),
                Condition(kind="executor", statement="claude", key="executor:claude"),
                Condition(kind="task", statement="free text"),
            ],
        ),
    )
    ctx = Context(tools=["pip"], permissions=["read_env"], facts={"in_ci": True}, executor="gpt-5")
    statuses = [c.status for c in ApplicabilityChecker().check(unit, ctx)]
    assert statuses == ["supported", "contradicted", "supported", "contradicted", "unresolved"]
    unknown = [c.status for c in ApplicabilityChecker().check(unit, Context())]
    assert unknown == ["unresolved"] * 5


def test_an_exclusion_condition_is_met_when_its_situation_does_not_hold(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    vendored = Condition(
        kind="environment",
        statement="the package is vendored in the repository",
        key="fact:vendored",
        excludes=True,
    )
    unit = env_check_lesson(repair_trajectory.id)
    unit = admit(
        store,
        unit.model_copy(
            update={"conditions": unit.conditions.model_copy(update={"items": [vendored]})}
        ),
    )
    checker = ApplicabilityChecker()
    assert [c.status for c in checker.check(unit, Context(facts={"vendored": True}))] == [
        "contradicted"
    ]
    assert [c.status for c in checker.check(unit, Context(facts={"vendored": False}))] == [
        "supported"
    ]
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    excluded = Selector(store).select(pool, Context(facts={"vendored": True}))
    assert excluded.excluded == [
        (unit.id, "contradicted: not when the package is vendored in the repository")
    ]
    unknown = Selector(store).select(pool, Context())
    assert unknown.items[0].open_checks == ["not when the package is vendored in the repository"]


def test_selection_excludes_installation_in_a_read_only_environment(store, repair_trajectory):
    """Survey Figure 'experience selection': with read-only permissions the agent selects
    environment inspection over an installation procedure it may not run."""
    store.put_trajectory(repair_trajectory)
    check = admit(store, env_check_lesson(repair_trajectory.id))
    install = admit(store, install_procedure(repair_trajectory.id))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    assert {c.unit.id for c in pool} == {check.id, install.id}
    selection = Selector(store).select(pool, Context(permissions=["read_env"]))
    assert selection.decision == "use"
    assert [s.unit.id for s in selection.items] == [check.id]
    assert selection.excluded == [(install.id, "contradicted: may modify the environment")]
    assert selection.items[0].open_checks == ["the tests run in the environment being inspected"]


def test_selection_asks_for_renewed_search_when_everything_is_excluded(store, repair_trajectory):
    install = admit(store, install_procedure(repair_trajectory.id))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    selection = Selector(store).select(pool, Context(permissions=[]))
    assert selection.decision == "renew_search" and selection.items == []
    assert install.id in selection.retrieved
    assert Selector(store).select([], Context()).decision == "none"


def test_an_exploration_turn_is_recorded_even_when_everything_is_excluded(
    store, repair_trajectory
):
    admit(store, install_procedure(repair_trajectory.id))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    selection = Selector(store, explore_every=1).select(pool, Context(permissions=[]))
    assert selection.decision == "renew_search" and selection.explored


def test_selection_adds_required_units_and_drops_near_duplicates(store):
    main = admit(
        store,
        lesson(
            "Use the deploy script.",
            "ModuleNotFoundError while deploying",
            reliability=Reliability(alpha=5),
        ),
    )
    dup = admit(store, lesson("Use the deploy script!", "ModuleNotFoundError while deploying"))
    helper = admit(store, lesson("Export DEPLOY_ENV first.", "before running the deploy script"))
    store.add_relation(Relation(type="similar_to", src=dup.id, dst=main.id, check="similarity"))
    store.add_relation(Relation(type="requires", src=main.id, dst=helper.id))
    pool = Retriever(store, EMBEDDER, expand_types=()).retrieve(IMPORT_QUERY)
    selection = Selector(store).select(pool, Context())
    ids = [s.unit.id for s in selection.items]
    assert main.id in ids and helper.id in ids
    assert len({main.id, dup.id} & set(ids)) == 1
    assert next(s for s in selection.items if s.unit.id == helper.id).source.startswith(
        "required by"
    )


def test_selection_prefers_newer_units_among_equals(store):
    from datetime import UTC, datetime

    from agentexp.utilization.retrieval import Candidate

    def dated(text, when, at, **kw):
        return admit(store, lesson(text, when, created_at=at, **kw))

    old = dated("Pin the version.", "dependency drift", datetime(2024, 1, 1, tzinfo=UTC))
    new = dated("Use a lockfile.", "dependency drift", datetime(2026, 1, 1, tzinfo=UTC))
    # A paper's publication time stands for when its findings date from.
    paper = dated(
        "Vendor the dependency.",
        "dependency drift",
        datetime(2026, 6, 1, tzinfo=UTC),
        source_time="2023-05",
    )
    pool = [Candidate(unit=u, score=1.0) for u in (old, paper, new)]
    ids = [s.unit.id for s in Selector(store).select(pool, Context()).items]
    assert ids == [new.id, old.id, paper.id]

    # Recency only breaks near-ties: a clearly better match still ranks first.
    pool = [Candidate(unit=old, score=1.0), Candidate(unit=new, score=0.8)]
    ids = [s.unit.id for s in Selector(store).select(pool, Context()).items]
    assert ids == [old.id, new.id]

    # Exact ties go to the newer unit even with the recency term off.
    pool = [Candidate(unit=old, score=1.0), Candidate(unit=new, score=1.0)]
    ids = [s.unit.id for s in Selector(store, recency_weight=0).select(pool, Context()).items]
    assert ids == [new.id, old.id]


def test_selection_respects_the_delivery_budget(store):
    for i in range(6):
        admit(
            store, lesson(f"Lesson {i} about ModuleNotFoundError.", f"import failure variant {i}")
        )
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    assert len(Selector(store, max_units=2).select(pool, Context()).items) == 2


def test_utility_counts_only_applied_outcomes(store):
    store.put_usage(UsageEvent(task="t", supplied=["u1"], outcome="success"))
    assert utility(store, "u1").observations == 0
    store.put_usage(UsageEvent(task="t", supplied=["u1"], applied=["u1"], outcome="failure"))
    store.put_usage(
        UsageEvent(task="t", supplied=["u1"], applied=["u1"], outcome="success", executor="m")
    )
    assert utility(store, "u1").observations == 2
    assert utility(store, "u1", executor="m").alpha == 2


# --- adaptation and application ---------------------------------------------------------------


def test_direct_use_renders_guidance_with_conditions_and_open_checks(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    admit(store, env_check_lesson(repair_trajectory.id))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    selection = Selector(store).select(pool, Context(permissions=["read_env"]))
    guidance = DirectUse().adapt(selection, IMPORT_QUERY, Context())
    [item] = guidance.items
    assert item.text == item.original and not item.adapted
    assert item.function == "decision"
    text = guidance.render()
    assert "Compare declared dependencies" in text
    assert "Applies when: tests fail at import time" in text
    assert "Check first: the tests run in the environment being inspected" in text


def test_empty_guidance_renders_nothing(store):
    selection = Selector(store).select([], Context())
    guidance = DirectUse().adapt(selection, IMPORT_QUERY, Context())
    assert guidance.is_empty() and guidance.render() == ""


def test_paper_units_state_their_basis_and_keep_the_title_out_of_the_prompt(store):
    paper_unit = admit(
        store,
        lesson(
            "Use three-phase internal debate for conflicting sources.",
            "ModuleNotFoundError or conflicting docs",
            source=(
                "doc:2026.acl-long.1651 — Debate-of-Thoughts: Resolving Knowledge Conflicts "
                "(passages not yet learned from)"
            ),
            reliability=Reliability(
                notes="Learned from a document; not yet observed in execution."
            ),
        ),
    )
    plain_unit = admit(
        store,
        lesson(
            "Check local wheels.",
            "ModuleNotFoundError offline",
            source="pack:bundle.jsonl",
        ),
    )
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    selection = Selector(store).select(pool, Context())
    guidance = DirectUse().adapt(selection, IMPORT_QUERY, Context())
    by_id = {i.unit_id: i for i in guidance.items}
    assert by_id[paper_unit.id].origin_title == "Debate-of-Thoughts: Resolving Knowledge Conflicts"
    assert by_id[plain_unit.id].origin_title is None
    assert by_id[paper_unit.id].basis == (
        "findings reported in one paper/document, under its own setting; "
        "not yet observed in execution"
    )
    assert by_id[plain_unit.id].basis is None
    text = guidance.render()
    # The agent is told what the item rests on, not which paper to credit.
    assert "Basis: findings reported in one paper/document" in text
    assert "Debate-of-Thoughts" not in text
    assert text.count("Basis:") == 1


def test_the_judge_sees_a_paper_units_basis(store):
    paper_unit = admit(
        store,
        lesson(
            "Use three-phase internal debate for conflicting sources.",
            "ModuleNotFoundError or conflicting docs",
            source="doc:Debate-of-Thoughts",
        ),
    )
    llm = ScriptedLLM([_reply()])
    selection = _judged(store, llm)
    assert selection.decision == "none"
    prompt = llm.calls[0].prompt
    assert "Basis: findings reported in one paper/document, under its own setting\n" in prompt
    assert "skip it unless the request is in that setting" in prompt
    assert "Debate-of-Thoughts" not in prompt and paper_unit.id not in prompt


def test_one_unit_per_source_document(store):
    first = admit(
        store,
        lesson("Check declared ModuleNotFoundError dependencies.", "import fails", source="doc:P"),
    )
    second = admit(
        store,
        lesson("Pin the ModuleNotFoundError package version.", "import fails", source="doc:P"),
    )
    other = admit(
        store,
        lesson("Check local ModuleNotFoundError wheels.", "import fails", source="doc:Q"),
    )
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    selection = Selector(store).select(pool, Context())
    ids = {s.unit.id for s in selection.items}
    assert other.id in ids and len(ids & {first.id, second.id}) == 1
    dropped = second.id if first.id in ids else first.id
    kept = first.id if first.id in ids else second.id
    assert (dropped, f"same document as {kept}") in selection.excluded


def test_a_judged_paper_item_keeps_its_setting_and_restating_keeps_its_subject(store):
    admit(
        store,
        lesson(
            "Use three-phase internal debate for conflicting sources.",
            "ModuleNotFoundError in a debate benchmark",
            source="doc:Debate-of-Thoughts",
        ),
    )
    llm = ScriptedLLM([_reply({"ref": "E1", "guidance": "Debate conflicting sources."})])
    selection = _judged(store, llm)
    assert "it never changes what the item is about" in llm.calls[0].prompt
    text = DirectUse().adapt(selection, IMPORT_QUERY, Context()).render()
    assert "Debate conflicting sources." in text
    assert "Applies when: ModuleNotFoundError in a debate benchmark" in text


def test_llm_adapter_rewrites_text_without_storing_new_units(store, repair_trajectory):
    check = admit(store, env_check_lesson(repair_trajectory.id))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    selection = Selector(store).select(pool, Context(permissions=["read_env"]))
    reply = json.dumps(
        {"items": [{"unit_id": check.id, "text": "Check that yaml is declared and installed."}]}
    )
    before = len(store.list_units())
    guidance = GuidanceSpecialization(ScriptedLLM([reply])).adapt(
        selection, IMPORT_QUERY, Context()
    )
    assert guidance.items[0].text == "Check that yaml is declared and installed."
    assert guidance.items[0].adapted and guidance.adapter == "guidance_specialization"
    assert len(store.list_units()) == before
    fallback = GuidanceSpecialization(ScriptedLLM(["?", "?"])).adapt(
        selection, IMPORT_QUERY, Context()
    )
    assert not fallback.items[0].adapted
    failed = GuidanceSpecialization(ScriptedLLM([])).adapt(  # the provider call raises
        selection, IMPORT_QUERY, Context()
    )
    assert failed.items and not failed.items[0].adapted and "fallback" in failed.adapter


def test_llm_adapter_keeps_the_stored_text_for_an_over_long_rewrite(store, repair_trajectory):
    check = admit(store, env_check_lesson(repair_trajectory.id))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    selection = Selector(store).select(pool, Context(permissions=["read_env"]))
    llm = ScriptedLLM([json.dumps({"items": [{"unit_id": check.id, "text": "y" * 100}]})])
    guidance = GuidanceSpecialization(llm, max_chars=50).adapt(selection, IMPORT_QUERY, Context())
    assert not guidance.items[0].adapted
    assert "Do not add sources, tools, commands" in llm.calls[0].prompt


def test_adapter_falls_back_if_rewriting_would_exceed_the_total_budget(store):
    unit = admit(store, lesson("Check ModuleNotFoundError.", "import failure"))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    selection = Selector(store).select(pool, Context())
    llm = ScriptedLLM([json.dumps({"items": [{"unit_id": unit.id, "text": "y" * 200}]})])
    adapter = adapter_from_name("guidance_specialization", llm, max_total_chars=100)
    guidance = adapter.adapt(selection, IMPORT_QUERY, Context())
    assert "fallback" in guidance.adapter
    assert guidance.items[0].text == selection.items[0].text


def test_adapter_from_name_resolves_and_validates():
    llm = ScriptedLLM([])
    assert adapter_from_name("direct").name == "direct"
    assert adapter_from_name("contextual_grounding", llm).name == "contextual_grounding"
    with pytest.raises(ValueError, match="needs an LLM"):
        adapter_from_name("contextual_grounding")
    for retired in ("nonexistent", "strategy_synthesis"):
        with pytest.raises(ValueError, match="unknown adapter"):
            adapter_from_name(retired, llm)


def test_library_defaults_to_direct_use_even_when_llm_is_set(store):
    assert ExperienceLibrary(store).adapter.name == "direct"
    assert ExperienceLibrary(store, llm=ScriptedLLM([])).adapter.name == "direct"


# --- judged selection -------------------------------------------------------------------------


def _judged(store, llm, **judge_options):
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    selector = Selector(store, max_units=8, judge=Judge(llm, **judge_options))
    return selector.select(pool, Context(permissions=["read_env"]), IMPORT_QUERY)


def _reply(*choices: dict) -> str:
    return json.dumps({"selected": list(choices)})


def test_judge_accepts_bracketed_refs(store, repair_trajectory):
    # Models echo the prompt's "[E1]" label; the choice must still count.
    check = admit(store, env_check_lesson(repair_trajectory.id))
    admit(store, lesson("Retry flaky ModuleNotFoundError imports.", "network mounts"))
    llm = ScriptedLLM([_reply({"ref": "[E1]", "guidance": "Check that yaml is declared."})])
    assert [s.unit.id for s in _judged(store, llm).items] == [check.id]


def test_selection_only_locks_points_and_delivers_original_guidance(store):
    unit = lesson("Fix ModuleNotFoundError. " + "detail " * 40, "missing import")
    unit.goal = "Resolve missing dependencies"
    unit.source = "doc:one study"
    unit.guidance.analysis = "The module is absent."
    unit.guidance.decision_guide = "Check requirements.txt first."
    unit.conditions.items.append(Condition(kind="task", statement="frozen image", excludes=True))
    unit = admit(store, unit)
    query = Query(task="Fix ModuleNotFoundError", points=["Which dependency?", "How to check?"])
    pool = Retriever(store, EMBEDDER).retrieve(query)
    llm = ScriptedLLM([_reply({"ref": "[E1]", "point": 2, "guidance": "invented"})])
    selector = Selector(store, judge=Judge(llm, adapt=False, separate_points=True))
    selection = selector.select(pool, Context(), query)
    [call] = llm.calls
    assert "1. Which dependency?" in call.prompt and "2. How to check?" in call.prompt
    assert "paper Goal: Resolve missing dependencies" in call.prompt
    assert "not when frozen image (unverified)" in call.prompt
    assert "Fix ModuleNotFoundError" in call.prompt
    assert unit.guidance.text not in call.prompt and "requirements.txt" not in call.prompt
    assert '"guidance":' not in call.prompt and '"reminder":' not in call.prompt
    assert '"points":' not in call.prompt
    [item] = DirectUse().adapt(selection, query, Context()).items
    assert item.point == query.points[1]
    assert item.text == unit.guidance_text() and not item.adapted


@pytest.mark.parametrize("point", [None, 0, 2])
def test_selection_only_requires_a_valid_planned_point(store, point):
    admit(store, lesson("Fix ModuleNotFoundError", "missing import"))
    query = Query(task="Fix ModuleNotFoundError", points=["What failed?"])
    pool = Retriever(store, EMBEDDER).retrieve(query)
    llm = ScriptedLLM([_reply({"ref": "E1", "point": point})])
    selection = Selector(store, judge=Judge(llm, adapt=False)).select(pool, Context(), query)
    assert not selection.items
    assert (pool[0].unit.id, "named no decision point") in selection.excluded


def test_selection_only_without_a_plan_can_list_points(store):
    admit(store, lesson("Fix ModuleNotFoundError", "missing import"))
    llm = ScriptedLLM(['{"points":["What failed?"],"selected":[{"ref":"E1","point":1}]}'])
    selection = _judged(store, llm, adapt=False)
    assert selection.points == ["What failed?"] and selection.items[0].point == 0
    assert '"points":' in llm.calls[0].prompt


def test_judge_keeps_what_fits_and_restates_it_for_the_request(store, repair_trajectory):
    check = admit(store, env_check_lesson(repair_trajectory.id))
    other = admit(store, lesson("Retry flaky ModuleNotFoundError imports.", "network mounts"))
    llm = ScriptedLLM(
        [_reply({"ref": "E1", "guidance": "Check that yaml is declared and installed."})]
    )
    selection = _judged(store, llm)
    assert [s.unit.id for s in selection.items] == [check.id]
    assert (other.id, "not chosen by the judge") in selection.excluded
    prompt = llm.calls[0].prompt
    # Fit is judged on every condition, with what the context already settled.
    assert "can inspect the environment (holds)" in prompt
    assert "the tests run in the environment being inspected (unverified)" in prompt
    assert check.id not in prompt and other.id not in prompt

    guidance = DirectUse().adapt(selection, IMPORT_QUERY, Context())
    [item] = guidance.items
    assert item.text == "Check that yaml is declared and installed."
    assert item.adapted and item.judged and item.original != item.text
    text = guidance.render()
    assert "Applies when" not in text and check.id not in text
    assert store.get_unit(check.id).guidance_text() == item.original


def test_judge_may_choose_none(store, repair_trajectory):
    admit(store, env_check_lesson(repair_trajectory.id))
    selection = _judged(store, ScriptedLLM([_reply()]))
    assert selection.decision == "none" and not selection.items
    assert "no candidate" in selection.reason


def test_a_failed_judge_supplies_nothing(store, repair_trajectory):
    admit(store, env_check_lesson(repair_trajectory.id))
    invalid = _judged(store, ScriptedLLM(["not json", "still not json"]))
    assert invalid.decision == "none" and not invalid.items
    assert "no valid JSON" in invalid.reason

    def down(prompt):
        raise ConnectionError("provider unavailable")

    failed = _judged(store, ScriptedLLM(down))
    assert failed.decision == "none" and "provider unavailable" in failed.reason
    assert all(reason == "judge failed" for _, reason in failed.excluded)


def test_judge_drops_unusable_answers_instead_of_cutting_them(store):
    a = admit(store, lesson("Lesson A on ModuleNotFoundError.", "import failure"))
    b = admit(store, lesson("Lesson B on ModuleNotFoundError.", "import failure"))
    c = admit(store, lesson("Lesson C on ModuleNotFoundError.", "import failure"))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    refs = {cand.unit.id: f"E{n}" for n, cand in enumerate(pool, 1)}
    llm = ScriptedLLM(
        [
            _reply(
                {"ref": "E9", "guidance": "unknown ref"},
                {"ref": refs[a.id], "guidance": "x" * 50},
                {"ref": refs[b.id], "guidance": "Do B."},
                {"ref": refs[b.id], "guidance": "Do B again."},
                {"ref": refs[c.id], "guidance": "Do C."},
            )
        ]
    )
    selector = Selector(store, max_units=8, judge=Judge(llm, limit=1, max_chars=40))
    selection = selector.select(pool, Context(), IMPORT_QUERY)
    assert [(s.unit.id, s.adapted) for s in selection.items] == [(b.id, "Do B.")]


def test_a_kept_unit_brings_what_it_requires(store):
    main = admit(store, lesson("Use the deploy script on ModuleNotFoundError.", "deploying"))
    helper = admit(store, lesson("Export DEPLOY_ENV first.", "before running the deploy script"))
    store.add_relation(Relation(type="requires", src=main.id, dst=helper.id))
    pool = Retriever(store, EMBEDDER, expand_types=()).retrieve(IMPORT_QUERY)
    llm = ScriptedLLM([_reply({"ref": "E1", "guidance": "Use the deploy script."})])
    selector = Selector(store, max_units=8, judge=Judge(llm))
    selection = selector.select(pool, Context(), IMPORT_QUERY)
    assert [s.unit.id for s in selection.items] == [main.id, helper.id]
    assert selection.items[1].adapted is None


# --- decision points (design.md section 1) -----------------------------------------------------


def _pointed(*choices: dict, points: list[str]) -> str:
    return json.dumps({"points": points, "selected": list(choices)})


def _refs(pool) -> dict[str, str]:
    return {cand.unit.id: f"E{n}" for n, cand in enumerate(pool, 1)}


def test_judge_lists_decision_points_and_attaches_each_item(store, repair_trajectory):
    check = admit(store, env_check_lesson(repair_trajectory.id))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    points = ["Which dependency is missing?", "How is the fix verified?"]
    llm = ScriptedLLM(
        [_pointed({"ref": _refs(pool)[check.id], "point": 2, "guidance": "Re-run the import."},
                  points=points)]
    )
    selector = Selector(store, max_units=8, judge=Judge(llm))
    selection = selector.select(pool, Context(), IMPORT_QUERY)
    assert selection.points == points
    assert [(s.unit.id, s.point) for s in selection.items] == [(check.id, 1)]
    assert "List the decision points of the request" in llm.calls[0].prompt

    # Points the judge listed alone, with only the candidates in view, do not lead coverage:
    # the item keeps the point it argues at, but the block opens with no list of points.
    guidance = DirectUse().adapt(selection, IMPORT_QUERY, Context())
    assert guidance.points == [] and guidance.items[0].point == points[1]
    text = guidance.render()
    assert text.startswith("Experience from earlier tasks")
    assert "Bears on: How is the fix verified?" in text
    assert "Which dependency is missing?" not in text


def test_points_the_query_brought_lead_as_an_unnumbered_checklist(store, repair_trajectory):
    check = admit(store, env_check_lesson(repair_trajectory.id))
    query = IMPORT_QUERY.model_copy(update={"points": ["Which dependency is missing?"]})
    pool = Retriever(store, EMBEDDER).retrieve(query)
    points = ["Which dependency is missing?", "How is the fix verified?"]
    llm = ScriptedLLM(
        [_pointed({"ref": _refs(pool)[check.id], "point": 2, "guidance": "Re-run the import."},
                  points=points)]
    )
    selection = Selector(store, max_units=8, judge=Judge(llm)).select(pool, Context(), query)
    guidance = DirectUse().adapt(selection, query, Context())
    assert guidance.points == points
    text = guidance.render()
    assert text.startswith("Questions this request turns on, for checking coverage only")
    assert "- Which dependency is missing?\n- How is the fix verified?" in text
    assert "Bears on: How is the fix verified?" in text
    # Nothing in the block reads as an outline for the answer to copy.
    assert "decision point" not in text.lower() and "1. Which" not in text
    assert text.index("Questions this request") < text.index("Experience from earlier tasks")


def test_an_item_attached_to_no_decision_point_is_dropped(store):
    a = admit(store, lesson("Lesson A on ModuleNotFoundError.", "import failure"))
    b = admit(store, lesson("Lesson B on ModuleNotFoundError.", "import failure"))
    c = admit(store, lesson("Lesson C on ModuleNotFoundError.", "import failure"))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    refs = _refs(pool)
    llm = ScriptedLLM(
        [
            _pointed(
                {"ref": refs[a.id], "guidance": "Do A."},
                {"ref": refs[b.id], "point": 7, "guidance": "Do B."},
                {"ref": refs[c.id], "point": 1, "guidance": "Do C."},
                points=["Which package provides the module?"],
            )
        ]
    )
    selection = Selector(store, max_units=8, judge=Judge(llm)).select(pool, Context(), IMPORT_QUERY)
    assert [s.unit.id for s in selection.items] == [c.id]
    assert (a.id, "named no decision point") in selection.excluded
    assert (b.id, "named no decision point") in selection.excluded


def test_given_points_are_kept_and_the_judges_numbers_follow_its_own_list(store):
    a = admit(store, lesson("Lesson A on ModuleNotFoundError.", "import failure"))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    query = IMPORT_QUERY.model_copy(update={"points": ["Which package is missing?"]})
    llm = ScriptedLLM(
        [
            _pointed(
                {"ref": _refs(pool)[a.id], "point": 3, "guidance": "Do A."},
                # an over-long point is dropped, not cut; numbering still follows this list
                points=["Which package is missing?", "x" * 300, "Pin it or not?"],
            )
        ]
    )
    selection = Selector(store, max_units=8, judge=Judge(llm)).select(pool, Context(), query)
    assert selection.points == ["Which package is missing?", "Pin it or not?"]
    assert selection.items[0].point == 1
    assert "1. Which package is missing?" in llm.calls[0].prompt


def test_given_points_reserve_space_when_the_judge_fills_the_list(store):
    a = admit(store, lesson("Lesson A on ModuleNotFoundError.", "import failure"))
    query = IMPORT_QUERY.model_copy(update={"points": ["Which package is missing?"]})
    pool = Retriever(store, EMBEDDER).retrieve(query)
    points = [f"Extra {i}?" for i in range(6)]
    llm = ScriptedLLM([_pointed(
        {"ref": _refs(pool)[a.id], "point": 2, "guidance": "Do A."}, points=points
    )])
    selection = Selector(store, judge=Judge(llm)).select(pool, Context(), query)
    g = DirectUse().adapt(selection, query, Context())
    assert g.points == query.points + points[:5]
    assert g.items[0].point == points[1]
    assert query.points[0] in g.render()


def test_a_judge_answer_without_points_keeps_its_items_under_the_querys_points(store):
    a = admit(store, lesson("Lesson A on ModuleNotFoundError.", "import failure"))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    query = IMPORT_QUERY.model_copy(update={"points": ["Which package is missing?"]})
    llm = ScriptedLLM([_reply({"ref": _refs(pool)[a.id], "guidance": "Do A."})])
    selection = Selector(store, max_units=8, judge=Judge(llm)).select(pool, Context(), query)
    assert [s.unit.id for s in selection.items] == [a.id]
    assert selection.items[0].point is None
    assert selection.points == ["Which package is missing?"]


def test_a_required_unit_argues_at_its_heads_decision_point(store):
    main = admit(store, lesson("Use the deploy script on ModuleNotFoundError.", "deploying"))
    helper = admit(store, lesson("Export DEPLOY_ENV first.", "before running the deploy script"))
    store.add_relation(Relation(type="requires", src=main.id, dst=helper.id))
    pool = Retriever(store, EMBEDDER, expand_types=()).retrieve(IMPORT_QUERY)
    llm = ScriptedLLM(
        [_pointed({"ref": "E1", "point": 1, "guidance": "Use the deploy script."},
                  points=["How is the fix deployed?"])]
    )
    selection = Selector(store, max_units=8, judge=Judge(llm)).select(pool, Context(), IMPORT_QUERY)
    assert [(s.unit.id, s.point) for s in selection.items] == [(main.id, 0), (helper.id, 0)]


def test_without_a_judge_the_querys_points_lead_the_guidance(store, repair_trajectory):
    admit(store, env_check_lesson(repair_trajectory.id))
    query = IMPORT_QUERY.model_copy(update={"points": ["Which package is missing?"]})
    pool = Retriever(store, EMBEDDER).retrieve(query)
    selection = Selector(store).select(pool, Context(), query)
    assert selection.points == ["Which package is missing?"]
    guidance = DirectUse().adapt(selection, query, Context())
    text = guidance.render()
    assert "- Which package is missing?" in text and "Bears on" not in text


def test_a_judge_without_points_asks_for_none(store, repair_trajectory):
    check = admit(store, env_check_lesson(repair_trajectory.id))
    llm = ScriptedLLM([_reply({"ref": "E1", "guidance": "Check yaml."})])
    selection = _judged(store, llm, points=False)
    assert [s.unit.id for s in selection.items] == [check.id]
    assert selection.points == [] and "decision points of the request" not in llm.calls[0].prompt


def test_separate_points_decomposes_without_candidates_and_locks_them(store):
    a = admit(store, lesson("Lesson A on ModuleNotFoundError.", "import failure"))
    b = admit(store, lesson("Lesson B on ModuleNotFoundError.", "import failure"))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    refs = _refs(pool)
    llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "points": [
                        "Which package provides the missing module?",
                        "How is the fix verified?",
                    ]
                }
            ),
            _reply(
                {"ref": refs[a.id], "point": 1, "guidance": "Check PyYAML."},
                {"ref": refs[b.id], "point": 5, "guidance": "Out of range."},
            ),
        ]
    )
    selection = Selector(store, max_units=8, judge=Judge(llm, separate_points=True)).select(
        pool, Context(), IMPORT_QUERY
    )
    assert len(llm.calls) == 2
    assert "[E1]" not in llm.calls[0].prompt
    assert "Lesson A" not in llm.calls[0].prompt
    assert '"points"' not in llm.calls[1].prompt
    assert selection.points == [
        "Which package provides the missing module?",
        "How is the fix verified?",
    ]
    assert [(s.unit.id, s.point) for s in selection.items] == [(a.id, 0)]
    assert (b.id, "named no decision point") in selection.excluded


def test_separate_points_reuses_and_locks_given_query_points(store):
    a = admit(store, lesson("Lesson A on ModuleNotFoundError.", "import failure"))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    query = IMPORT_QUERY.model_copy(update={"points": ["Which package is missing?"]})
    llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "points": ["Invented candidate point?"],
                    "selected": [{"ref": _refs(pool)[a.id], "point": 1, "guidance": "Check it."}],
                }
            )
        ]
    )
    selection = Selector(store, max_units=8, judge=Judge(llm, separate_points=True)).select(
        pool, Context(), query
    )
    assert len(llm.calls) == 1
    assert selection.points == ["Which package is missing?"]
    assert [(s.unit.id, s.point) for s in selection.items] == [(a.id, 0)]


def test_rendered_guidance_frames_points_as_non_exhaustive_and_natural(store, repair_trajectory):
    admit(store, env_check_lesson(repair_trajectory.id))
    query = IMPORT_QUERY.model_copy(update={"points": ["Which package is missing?"]})
    pool = Retriever(store, EMBEDDER).retrieve(query)
    guidance = DirectUse().adapt(Selector(store).select(pool, Context(), query), query, Context())
    text = guidance.render()
    assert text.startswith("Questions this request turns on, for checking coverage only")
    assert "not an exhaustive outline" in text
    assert "organized naturally" in text
    assert "single-paper findings" in text


def _ref_of(prompt: str, marker: str) -> str:
    """The judge prompt's reference for the candidate whose block contains ``marker``."""
    for block in prompt.split("\n[E")[1:]:
        if marker in block:
            return "E" + block.split("]", 1)[0]
    raise AssertionError(f"{marker!r} is not among the candidates")


def test_candidate_pool_and_supply_limits_are_independent(store):
    for i in range(9):
        admit(store, lesson(f"ModuleNotFoundError check {i}", f"import failure {i}"))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    llm = ScriptedLLM([_reply(*({"ref": f"E{i}", "guidance": f"Step {i}"} for i in range(1, 10)))])
    selector = Selector(store, max_candidates=8, max_units=6, judge=Judge(llm, limit=6))
    selection = selector.select(pool, Context(), IMPORT_QUERY)
    prompt = llm.calls[0].prompt
    assert "[E8]" in prompt and "[E9]" not in prompt and "Choose at most 6" in prompt
    assert len(selection.items) == 6


@pytest.mark.parametrize("judging", [True, False])
def test_strict_character_budget_applies_to_first_item(store, judging):
    admit(store, lesson("Check ModuleNotFoundError.", "import failure"))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    llm = ScriptedLLM([_reply({"ref": "E1", "guidance": "Check the import."})])
    selector = Selector(store, max_chars=5, strict_budget=True, judge=Judge(llm) if judging else None)
    selection = selector.select(pool, Context(), IMPORT_QUERY)
    assert not selection.items
    assert selection.excluded[0][1] == "over the delivery budget"


@pytest.mark.parametrize("max_units,max_chars", [(8, 120), (2, 8000)])
def test_a_judged_unit_is_dropped_with_what_it_requires_over_the_budget(store, max_units, max_chars):
    first = admit(store, lesson("Read the traceback on ModuleNotFoundError.", "import failure"))
    main = admit(store, lesson("Use the deploy script on ModuleNotFoundError.", "deploying"))
    helper = admit(
        store, lesson("Export DEPLOY_ENV first. " + "Details. " * 30, "before the deploy script")
    )
    store.add_relation(Relation(type="requires", src=main.id, dst=helper.id))
    pool = Retriever(store, EMBEDDER, expand_types=()).retrieve(IMPORT_QUERY)

    def answer(prompt: str) -> str:
        return _reply(
            {"ref": _ref_of(prompt, "Read the traceback"), "guidance": "Read the traceback."},
            {"ref": _ref_of(prompt, "deploy script on"), "guidance": "Use the deploy script."},
        )

    selector = Selector(
        store, max_candidates=8, max_units=max_units, max_chars=max_chars,
        judge=Judge(ScriptedLLM(answer)),
    )
    selection = selector.select(pool, Context(), IMPORT_QUERY)
    # The helper does not fit next to the first unit, and the unit that requires it does not
    # enter without it.
    assert [s.unit.id for s in selection.items] == [first.id]
    reasons = dict(selection.excluded)
    assert reasons[main.id] == reasons[helper.id] == "over the delivery budget with what it requires"


# --- reminders --------------------------------------------------------------------------------


def _habit(trajectory_id: str) -> ExperienceUnit:
    return env_check_lesson(trajectory_id).model_copy(
        update={"reminder": "Inspect the environment before editing code."}
    )


def test_reminders_restate_habits_of_the_supplied_units(store, repair_trajectory):
    admit(store, _habit(repair_trajectory.id))
    admit(store, lesson("Read the traceback on ModuleNotFoundError.", "import failure"))
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    selection = Selector(store).select(pool, Context(permissions=["read_env"]))
    guidance = DirectUse().adapt(selection, IMPORT_QUERY, Context())
    assert guidance.render_reminders() == (
        "Before you continue, check:\n- Inspect the environment before editing code."
    )
    assert "Inspect the environment before editing code" not in guidance.render()
    empty = DirectUse().adapt(Selector(store).select([], Context()), IMPORT_QUERY, Context())
    assert empty.render_reminders() == ""


def test_the_judge_restates_reminders_for_the_request(store, repair_trajectory):
    admit(store, _habit(repair_trajectory.id))
    restated = _judged(
        store,
        ScriptedLLM(
            [_reply({"ref": "E1", "guidance": "Check yaml.", "reminder": "Is yaml installed?"})]
        ),
    )
    assert restated.items[0].reminder == "Is yaml installed?"
    kept = _judged(store, ScriptedLLM([_reply({"ref": "E1", "guidance": "Check yaml."})]))
    assert kept.items[0].reminder == "Inspect the environment before editing code."


# --- focus over the shared task ---------------------------------------------------------------


def test_the_current_focus_outranks_the_task_every_step_shares(store):
    task_unit = admit(
        store,
        lesson(
            "Run the failing tests of the inventory service in isolation.",
            "failing tests of the inventory service",
        ),
    )
    focus_unit = admit(
        store, lesson("Compare the yaml version with the lock file.", "yaml parse error")
    )
    query = Query(
        task="Make the failing tests of the inventory service pass",
        subgoal="resolve the yaml parse error",
    )
    # Searched as one text, the two units tie; the subgoal is what sets this step apart.
    pool = Retriever(store, EMBEDDER).retrieve(query)
    assert [c.unit.id for c in pool] == [focus_unit.id, task_unit.id]
    assert pool[0].score > pool[1].score
    task_only = [c.unit.id for c in Retriever(store, EMBEDDER).retrieve(Query(task=query.task))]
    assert task_only[0] == task_unit.id


def test_decision_guide_is_delivered_unless_turned_off(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    lesson = env_check_lesson(repair_trajectory.id)
    lesson = lesson.model_copy(
        update={
            "guidance": lesson.guidance.model_copy(
                update={"analysis": "The package is missing.", "decision_guide": "Weigh it up."}
            )
        }
    )
    unit = admit(store, lesson)
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)

    def delivered(**options):
        selection = Selector(store, **options).select(pool, Context())
        [item] = [s for s in selection.items if s.unit.id == unit.id]
        return DirectUse().adapt(selection, IMPORT_QUERY, Context()).render(), item

    text, _ = delivered()
    assert "Why: The package is missing." in text and "How to decide: Weigh it up." in text
    text, item = delivered(deliver_decision_guide=False)
    assert "Why: The package is missing." in text and "How to decide" not in text
    assert len(item.text) < len(unit.guidance_text())  # the budget counts what is delivered
    assert store.get_unit(unit.id).guidance.decision_guide == "Weigh it up."


def _guided(store, text: str, when: str, decision_guide: str) -> ExperienceUnit:
    unit = ExperienceUnit(
        guidance=Lesson(text=text, analysis="It breaks.", decision_guide=decision_guide),
        conditions=Conditions(when=when),
    )
    return admit(store, unit)


def test_only_the_top_units_carry_their_decision_guide(store):
    first = _guided(store, "Pin the yaml version.", "yaml import fails", "Weigh pinning.")
    second = _guided(store, "Check the yaml lock file.", "yaml lock file", "Weigh locking.")
    query = Query(task="yaml import fails", subgoal="yaml lock file")
    pool = Retriever(store, EMBEDDER).retrieve(query)

    def supplied(**options):
        selection = Selector(store, **options).select(pool, Context())
        return {s.unit.id: s for s in selection.items}

    items = supplied()
    top, other = (first, second) if pool[0].unit.id == first.id else (second, first)
    assert "How to decide" in items[top.id].text and not items[top.id].condensed
    assert "How to decide" not in items[other.id].text and items[other.id].condensed
    assert "Why: It breaks." in items[other.id].text  # the analysis stays
    assert all("How to decide" in s.text for s in supplied(decision_guide_units=None).values())
    assert store.get_unit(other.id).guidance.decision_guide  # the stored unit keeps it


def test_a_unit_that_does_not_fit_is_condensed_before_a_lower_one_takes_its_room(store):
    long_guide = "Weigh it: " + "the trade-off matters here. " * 20
    top = _guided(store, "Pin the yaml version.", "yaml import fails", "Weigh pinning.")
    middle = _guided(store, "Check the yaml lock file.", "yaml import fails", long_guide)
    low = admit(store, lesson("Read the yaml docs.", "yaml"))
    pool = Retriever(store, EMBEDDER).retrieve(Query(task="yaml import fails"))
    ranked = [c.unit.id for c in pool]
    assert ranked.index(middle.id) < ranked.index(low.id)
    room = len(top.guidance_text(details=True)) + len(
        middle.guidance_text(decision_guide=False, details=True)
    )
    selection = Selector(store, max_chars=room, decision_guide_units=None).select(pool, Context())
    items = {s.unit.id: s for s in selection.items}
    assert middle.id in items and items[middle.id].condensed
    assert low.id not in items


def test_condensed_text_is_recorded_as_what_the_agent_read(store):
    _guided(store, "Pin the yaml version.", "yaml import fails", "Weigh pinning.")
    second = _guided(store, "Check the yaml lock file.", "yaml import fails", "Weigh locking.")
    lib = ExperienceLibrary(store)
    guidance = lib.utilize("yaml import fails")
    event = store.get_usage(guidance.usage_id)
    condensed = [i for i in guidance.items if i.condensed]
    assert condensed and event.supplied_text == {i.unit_id: i.text for i in condensed}
    assert "How to decide" not in event.supplied_text.get(second.id, "")


def test_a_pitfall_is_found_by_the_action_about_to_be_taken(store):
    def lesson(text: str, when: str) -> ExperienceUnit:
        return admit(store, ExperienceUnit(guidance=Lesson(text=text), conditions=Conditions(when=when)))

    pitfall = lesson(
        "Never rm the shared workspace directory: it corrupts the incremental cache.",
        "freeing space on a shared build agent",
    )
    for i in range(4):
        lesson(f"Build agent disk check {i}: free space on the build agent disk.", "build agent disk")
    task = "Free disk space on the build agent"
    assert Query(task=task, next_action="rm -rf workspace").focus_text() == "rm -rf workspace"
    retriever = Retriever(store, EMBEDDER, pool_size=3)
    by_task = [c.unit.id for c in retriever.retrieve(Query(task=task))]
    before_acting = retriever.retrieve(Query(task=task, next_action="rm -rf workspace"))
    assert pitfall.id not in by_task
    assert before_acting[0].unit.id == pitfall.id


def test_each_decision_point_is_searched_as_a_focus_of_its_own(store):
    def lesson(text: str, when: str) -> ExperienceUnit:
        return admit(store, ExperienceUnit(guidance=Lesson(text=text), conditions=Conditions(when=when)))

    workspace = lesson(
        "Never rm the shared workspace directory: it corrupts the incremental cache.",
        "freeing space on a shared build agent",
    )
    images = lesson(
        "Prune dangling docker images only; tagged images are pinned by release jobs.",
        "docker images on a build agent",
    )
    for i in range(4):
        lesson(f"Build agent disk check {i}: free space on the build agent disk.", "build agent disk")
    task = "Free disk space on the build agent"
    points = ["whether to rm the workspace directory", "which docker images to prune"]
    assert Query(task=task, points=points).focus_text() == ""
    retriever = Retriever(store, EMBEDDER, pool_size=3)
    by_task = [c.unit.id for c in retriever.retrieve(Query(task=task))]
    by_points = [c.unit.id for c in retriever.retrieve(Query(task=task, points=points))]
    assert workspace.id not in by_task and images.id not in by_task
    assert set(by_points[:2]) == {workspace.id, images.id}


def test_a_unit_counts_by_the_decision_point_it_matches_best(store):
    def lesson(text: str, when: str) -> ExperienceUnit:
        return admit(store, ExperienceUnit(guidance=Lesson(text=text), conditions=Conditions(when=when)))

    secret = lesson("Secret rotation ordering: roll the secret before the deploy.", "secret rotation")
    rollback = lesson("Rollback threshold window: watch ten minutes.", "rollback threshold window")
    both = lesson("Ordering the secret and the rollback window.", "deploy ordering")
    points = ["secret rotation ordering", "rollback threshold window"]
    pool = Retriever(store, None, pool_size=2).retrieve(
        Query(task="Release the billing service", points=points)
    )
    # Summed over points, the unit touching both weakly would come first and push out one
    # point's answer; counted by its best point, each point keeps its own.
    assert {c.unit.id for c in pool} == {secret.id, rollback.id}
    assert both.id not in {c.unit.id for c in pool}


def test_decision_points_that_miss_what_the_task_names_do_not_lose_it(store):
    def lesson(text: str, when: str) -> ExperienceUnit:
        return admit(store, ExperienceUnit(guidance=Lesson(text=text), conditions=Conditions(when=when)))

    named = lesson("Database password changes restart connection pools.", "ledger database password")
    lesson("Secret rotation overlap: keep both keys valid.", "secret rotation overlap")
    lesson("Settlement run window: no pool restarts.", "settlement run window")
    lesson("Secret handling and overlap.", "secret handling")
    lesson("Run window planning.", "planning a run window")
    pool = Retriever(store, None, pool_size=3).retrieve(
        Query(
            task="Change the ledger database password",
            points=["secret rotation overlap", "settlement run window"],
        )
    )
    # The analysis named neither the password nor the database; the task did.
    assert named.id in {c.unit.id for c in pool}


def test_decision_points_share_one_consultation(store):
    lib = ExperienceLibrary(store)
    unit = admit(
        store,
        ExperienceUnit(
            guidance=Lesson(text="Prune dangling docker images only."),
            conditions=Conditions(when="docker images on a build agent"),
        ),
    )
    before = len(store.list_usage())
    inspection = lib.consult_inspected(
        "Free disk space on the build agent", points=["which docker images to prune", " "]
    )
    assert unit.id in inspection.guidance.unit_ids()
    assert len(store.list_usage()) == before + 1


# --- dependencies, alternatives, relevance, and the in-episode loop ----------------------------


def _requiring(store, permissions="permission:write_env"):
    main = admit(store, lesson("Run the migration script.", "ModuleNotFoundError while deploying"))
    helper = admit(
        store,
        ExperienceUnit(
            guidance=Lesson(text="Install the migration tool."),
            conditions=Conditions(
                when="before the migration script",
                items=[Condition(kind="permission", statement="may install", key=permissions)],
            ),
        ),
    )
    store.add_relation(Relation(type="requires", src=main.id, dst=helper.id))
    return main, helper


def test_a_unit_whose_requirement_cannot_be_supplied_is_not_supplied(store):
    main, helper = _requiring(store)
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    selection = Selector(store).select(pool, Context(permissions=[]))
    assert main.id not in [s.unit.id for s in selection.items]
    assert any(i == main.id and why.startswith(f"requires {helper.id}") for i, why in
               selection.excluded)


def test_a_unit_enters_with_its_requirements_or_not_at_all(store):
    main, helper = _requiring(store)
    pool = Retriever(store, EMBEDDER).retrieve(IMPORT_QUERY)
    one = Selector(store, max_units=1).select(pool, Context())
    assert main.id not in [s.unit.id for s in one.items]
    two = Selector(store, max_units=2).select(pool, Context())
    assert {s.unit.id for s in two.items} == {main.id, helper.id}


def test_a_judge_keeping_a_unit_keeps_its_requirement_chosen_separately(store):
    main, helper = _requiring(store)
    pool = Retriever(store, EMBEDDER, expand_types=()).retrieve(IMPORT_QUERY)
    pool.sort(key=lambda c: c.unit.id != helper.id)  # the helper is chosen on its own first
    pool[0].score, pool[1].score = 1.0, 0.5

    def answer(prompt):
        ref = "E1" if "[E1] lesson" in prompt and prompt.index("Run the migration") < prompt.index(
            "Install the migration"
        ) else "E2"
        return json.dumps({"selected": [{"ref": ref, "guidance": "Run it."}]})

    selection = Selector(store, judge=Judge(ScriptedLLM(answer))).select(
        pool, Context(), IMPORT_QUERY
    )
    assert [s.unit.id for s in selection.items] == [main.id, helper.id]


def test_identical_guidance_is_delivered_once_without_an_embedder(store):
    admit(store, lesson("Check the lock file.", "ModuleNotFoundError after a merge"))
    admit(store, lesson("check the lock file", "ModuleNotFoundError after a merge"))
    pool = Retriever(store, None).retrieve(IMPORT_QUERY)
    assert len(pool) == 2 and len(Selector(store).select(pool, Context()).items) == 1


def test_an_alternative_is_reached_and_only_one_of_the_two_is_supplied(store, repair_trajectory):
    install = admit(store, install_procedure(repair_trajectory.id))
    vendor = admit(store, lesson("Copy the wheel into vendor/.", "offline build"))
    store.add_relation(Relation(type="alternative_to", src=vendor.id, dst=install.id))
    pool = Retriever(store, None).retrieve(IMPORT_QUERY)
    assert vendor.id in [c.unit.id for c in pool]
    read_only = Selector(store).select(pool, Context(permissions=[]))
    assert [s.unit.id for s in read_only.items] == [vendor.id]
    writable = Selector(store).select(pool, Context(permissions=["write_env"]))
    assert len(writable.items) == 1


def test_min_relevance_leaves_a_poor_match_out(store):
    unit = admit(store, lesson("Rotate the signing keys yearly.", "tests of key rotation"))
    pool = Retriever(store, None).retrieve(IMPORT_QUERY)
    assert Selector(store).select(pool, Context()).items
    strict = Selector(store, min_relevance=0.5).select(pool, Context())
    assert not strict.items and strict.excluded[0][0] == unit.id


def test_a_procedure_is_delivered_with_preconditions_parameters_and_end(store):
    unit = admit(
        store,
        ExperienceUnit(
            guidance=Procedure(
                name="deploy",
                steps=["push {tag}"],
                params={"tag": "release tag"},
                preconditions=["the build passed"],
                termination="the health check is green",
            ),
            conditions=Conditions(when="ModuleNotFoundError while deploying"),
        ),
    )
    pool = Retriever(store, None).retrieve(IMPORT_QUERY)
    text = DirectUse().adapt(Selector(store).select(pool, Context()), IMPORT_QUERY, Context())
    for part in ("the build passed", "{tag}: release tag", "Done when: the health check"):
        assert part in text.render()
    assert "the build passed" not in unit.guidance_text()  # the index keys stay lean


def test_gain_of_the_executor_ranks_when_it_has_enough_data(store):
    record = {"sufficient": True, "gain": -1.0}
    record["executors"] = {"m": {"sufficient": True, "gain": 1.0},
                           "n": {"sufficient": False, "gain": 1.0}}
    store.set_meta("gain:u", json.dumps(record))
    assert gain_weight(store, "u", "m") == 1.0
    assert gain_weight(store, "u", "n") == gain_weight(store, "u") == 0.0


def test_loop_trigger_fires_once_per_run_of_identical_steps():
    step = Step(action="submit form", observation="saved")
    trigger = LoopTrigger()
    decide = lambda n: trigger.decide(TriggerState(task="t", history=[step] * n)).consult  # noqa: E731
    assert [decide(n) for n in (2, 3, 4)] == [False, True, False]


def test_everything_excluded_searches_once_past_the_pool(repair_trajectory):
    lib = ExperienceLibrary(SQLiteGraphStore(":memory:"), retriever_options={"pool_size": 1})
    store = lib.store
    for unit in (install_procedure(repair_trajectory.id), lesson(
        "Read the traceback.", "inventory tests fail")):
        store.put_unit(unit.model_copy(update={"status": "admitted"}))
        index_unit(store, None, unit)
    inspection = lib.inspect(
        IMPORT_QUERY.task, [Step(action="pytest", error=IMPORT_QUERY.symptoms[0])],
        Context(permissions=[]),
    )
    assert inspection.selection.searches == 2 and len(inspection.selection.items) == 1


def test_inspect_reports_each_step_in_order(repair_trajectory):
    lib = ExperienceLibrary(SQLiteGraphStore(":memory:"), retriever_options={"pool_size": 1})
    store = lib.store
    for unit in (install_procedure(repair_trajectory.id), lesson(
        "Read the traceback.", "inventory tests fail")):
        store.put_unit(unit.model_copy(update={"status": "admitted"}))
        index_unit(store, None, unit)
    seen = []
    inspection = lib.inspect(
        IMPORT_QUERY.task, [Step(action="pytest", error=IMPORT_QUERY.symptoms[0])],
        Context(permissions=[]), points=[" which package provides yaml ", ""],
        on_stage=lambda stage, data: seen.append((stage, data)),
    )
    stages = [stage for stage, _ in seen]
    # Every candidate of the first pool is excluded, so the search is renewed once.
    assert stages == [
        "query", "retrieve", "retrieved", "select", "selected",
        "retrieve", "retrieved", "select", "selected", "adapt", "adapted",
    ]
    assert seen[0][1].points == ["which package provides yaml"] == inspection.query.points
    assert seen[5][1] == "again" and seen[-1][1] is inspection.guidance


@pytest.mark.parametrize("budget", [1, 2])
def test_revision_merges_interleaved_feedback_and_rechecks_budget(store, budget):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    entered, release = Event(), Event()

    def reply(prompt):
        if "Feedback: slow" in prompt:
            entered.set()
            assert release.wait(10)
        return '{"items": []}'

    admit(store, lesson("Check the lock file.", "ModuleNotFoundError after a merge"))
    lib = ExperienceLibrary(store, llm=ScriptedLLM(reply), adapter=DirectUse())
    task = "Fix the ModuleNotFoundError after the merge"
    g = lib.episode(task, mode="frozen").consult()
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(lib.revise, g, "slow", task, max_revisions=budget)
        try:
            assert entered.wait(10)
            lib.record_outcome(g.usage_id, outcome="success", applied=g.unit_ids())
            lib.revise(g, "fast", task, max_revisions=budget)
        finally:
            release.set()
        assert future.result().is_empty() == (budget == 1)
    event = store.get_usage(g.usage_id)
    assert event.outcome == "success" and event.applied == g.unit_ids()
    assert [r.feedback for r in event.revisions] == ["fast", "slow"][:budget]
    assert event.cost.llm_calls == 2


def test_an_episode_marks_repeats_and_revises_within_a_budget(store):
    admit(store, lesson("Check the lock file.", "ModuleNotFoundError after a merge"))
    llm = ScriptedLLM(
        lambda prompt: json.dumps(
            {"items": [{"unit_id": prompt.split("unit_id: ")[1].split()[0], "text": "Check it."}]}
        )
    )
    lib = ExperienceLibrary(store, llm=llm, adapter=DirectUse())
    episode = lib.episode("Fix the ModuleNotFoundError after the merge", mode="frozen")
    first = episode.consult()
    again = episode.consult()
    assert not first.items[0].repeated and again.items[0].repeated
    revised = episode.revise(again, "there is no lock file")
    assert revised.items[0].text == "Check it." and revised.usage_id == again.usage_id
    episode.revise(revised, "still wrong")
    spent = episode.revise(revised, "still wrong")
    assert spent.is_empty() and "budget" in spent.reason
    event = store.get_usage(again.usage_id)
    assert len(event.revisions) == 2 and event.cost.llm_calls == 2
    unit_id = first.unit_ids()[0]
    lib.retire(unit_id, "wrong")
    lib.purge(unit_id, "wrong")
    assert all(not r.supplied_text for r in store.get_usage(again.usage_id).revisions)


def test_maintenance_asks_how_an_admitted_unit_relates_to_others(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    old = admit(store, lesson("Export DEPLOY_ENV first.", "ModuleNotFoundError while deploying"))
    new = env_check_lesson(repair_trajectory.id)
    store.put_unit(new)
    answer = json.dumps({"relations": [{"ref": "N1", "type": "requires"}]})
    lib = ExperienceLibrary(
        store, llm=ScriptedLLM(lambda _: answer), policy=MaintenancePolicy(judge_relations=True)
    )
    lib.maintain([new], sweep=False)
    [relation] = store.relations(new.id, types=["requires"])
    assert relation.dst == old.id and relation.check == "llm_judged"


def test_goal_keys_outrank_noisy_source_task_keys_and_reach_the_judge(store):
    from agentexp.model import EvidenceRef, Step, Trajectory

    noisy_traj = Trajectory(
        task="Reduce first-token latency in streaming inference while refactoring billing handler",
        steps=[Step(action="edit", observation="ok")],
        outcome="success",
    )
    store.put_trajectory(noisy_traj)
    # Distractor only mentions latency inside its raw source trajectory task prompt ("task" key).
    distractor = admit(
        store,
        ExperienceUnit(
            goal="Refactor billing webhook handler",
            guidance=Lesson(text="Split webhook signature verification into middleware."),
            conditions=Conditions(when="refactoring billing routes"),
            evidence=[EvidenceRef(trajectory_id=noisy_traj.id, step_span=(0, 0))],
        ),
    )
    # Target unit governs the actual goal directly ("goal" key).
    target = admit(
        store,
        ExperienceUnit(
            goal="Reduce first-token latency in streaming inference",
            guidance=Lesson(text="Enable prefix KV-cache reuse across shared system prompts."),
            conditions=Conditions(when="serving multi-turn requests"),
        ),
    )
    query = Query(task="Reduce first-token latency in streaming inference")
    ranked = Retriever(store, EMBEDDER).retrieve(query)
    ids = [c.unit.id for c in ranked]
    assert ids.index(target.id) < ids.index(distractor.id)

    llm = ScriptedLLM([_reply({"ref": "E1", "guidance": "Reuse prefix KV cache."})])
    judge = Judge(llm, limit=1)
    selected = Selector(store, judge=judge, max_units=4).select(ranked, Context(), query)
    assert [s.unit.id for s in selected.items] == [target.id]
    assert "Goal: Reduce first-token latency in streaming inference" in llm.calls[0].prompt
