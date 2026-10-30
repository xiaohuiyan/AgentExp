import json

from helpers import EMBEDDER, admit, env_check_lesson, install_procedure

from agentexp.llm import ScriptedLLM
from agentexp.model import (
    Condition,
    Conditions,
    ExperienceUnit,
    Lesson,
    Relation,
    Reliability,
    Step,
    UsageEvent,
)
from agentexp.utilization import (
    AnyTrigger,
    ApplicabilityChecker,
    BeforeIrreversibleTrigger,
    Context,
    DirectUse,
    ErrorTrigger,
    GuidanceSpecialization,
    ManualTrigger,
    Query,
    Retriever,
    Selector,
    TaskStartTrigger,
    TriggerState,
    utility,
)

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
    assert Retriever(store, EMBEDDER).retrieve(Query(task="translate a poem into French")) == []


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
