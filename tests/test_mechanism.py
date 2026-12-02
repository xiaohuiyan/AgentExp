"""The learning mechanism as a versioned object (survey sections 2.5 and 7.5): an id derived
from the configuration, a registry with provenance, and the id stamped on what it produced."""

import pytest
from test_evaluation_protocols import agent, task
from test_io import write_skill

from agentexp import ExperienceLibrary
from agentexp.evaluation import LearningConfig, checkpoint_audit, mechanism_contrast
from agentexp.formation import default_formers
from agentexp.llm.base import ScriptedLLM
from agentexp.maintenance import MaintenancePolicy
from agentexp.mechanism import Provenance, code_version, lineage
from agentexp.utilization import Context

QUERY = "tests fail at import time with ModuleNotFoundError"


class ThresholdFormer:
    name = "threshold"

    def __init__(self, threshold: int) -> None:
        self.threshold = threshold

    def form(self, trajectory, context):
        from agentexp.formation import FormationResult

        return FormationResult()


def test_the_id_follows_the_configuration_not_the_store_or_credentials():
    a, b = ExperienceLibrary.open(":memory:"), ExperienceLibrary.open(":memory:")
    assert a.mechanism.id == b.mechanism.id == a.fork().mechanism.id
    # Two clients of the same model are one mechanism, whatever they would answer.
    one = ExperienceLibrary.open(":memory:", llm=ScriptedLLM(["x"]))
    two = ExperienceLibrary.open(":memory:", llm=ScriptedLLM(["y", "z"]))
    assert one.mechanism.id == two.mechanism.id != a.mechanism.id

    tuned = a.fork(policy=MaintenancePolicy(min_applied=7))
    assert tuned.mechanism.id != a.mechanism.id
    assert tuned.mechanism.parent_id == a.mechanism.id
    assert tuned.mechanism.changes(a.mechanism) == ["policy"]
    low, high = (a.fork(formers=[ThresholdFormer(t)]) for t in (1, 2))
    assert low.mechanism.id != high.mechanism.id
    assert set(code_version()) == {"formation", "maintenance", "organization", "utilization"}


def test_formed_units_history_and_consultations_carry_the_mechanism(repair_trajectory, tmp_path):
    lib = ExperienceLibrary.open(":memory:")
    units = lib.form(repair_trajectory).units
    assert units and {u.mechanism_id for u in units} == {lib.mechanism.id}
    lib.maintain()
    history = lib.store.history(units[0].id)
    assert {h.mechanism_id for h in history} == {lib.mechanism.id}
    g = lib.utilize(QUERY, [], Context())
    assert lib.store.get_usage(g.usage_id).mechanism_id == lib.mechanism.id
    assert lib.stats()["mechanism"] == lib.mechanism.id

    # Authored units were not formed by any mechanism.
    imported = lib.import_skills(write_skill(tmp_path))
    assert imported and all(u.mechanism_id is None for u in imported)


def test_revisions_record_provenance_and_survive_reopening(repair_trajectory, tmp_path):
    path = tmp_path / "lib.db"
    lib = ExperienceLibrary.open(path)
    original = lib.mechanism
    with pytest.raises(ValueError):
        lib.revise_mechanism(Provenance(produced_by="agent"))
    revised = lib.revise_mechanism(
        Provenance(produced_by="agent", informed_by=[repair_trajectory.id], selection="DiD +0.2"),
        policy=MaintenancePolicy(min_applied=3),
    )
    assert revised.mechanism.provenance.produced_by == "agent"
    assert revised.mechanism.provenance.informed_by == [repair_trajectory.id]
    assert [r.id for r in lineage(revised.store, revised.mechanism.id)] == [
        revised.mechanism.id,
        original.id,
    ]
    formed = revised.form(repair_trajectory).units
    assert {u.mechanism_id for u in formed} == {revised.mechanism.id}
    revised.close()

    # Reopening with the original configuration reactivates it; its record is unchanged.
    again = ExperienceLibrary.open(path)
    assert again.mechanism == original
    assert [r.id for r, _ in again.mechanisms()] == [original.id, revised.mechanism.id, original.id]
    again.close()


def test_a_contrast_needs_two_mechanisms_and_reports_what_they_formed():
    empty = ExperienceLibrary.open(":memory:", sweep_every=1)
    stream, audit = [task("a", easy=True)], [task("held-out")]
    same = checkpoint_audit(
        agent, empty, stream, audit, checkpoints=[0, 1],
        configs=[LearningConfig("updates"), LearningConfig("fixed", updates=False)],
    )
    with pytest.raises(ValueError, match="same mechanism"):
        mechanism_contrast(same, "updates", "fixed")

    revised = LearningConfig(
        "procedures_only",
        configure=lambda lib: lib.fork(formers=default_formers(None)[-1:]),
    )
    report = checkpoint_audit(
        agent, empty, stream, audit, checkpoints=[0, 1],
        configs=[LearningConfig("original"), revised],
    )
    contrast = mechanism_contrast(report, "original", "procedures_only")
    assert contrast.changes == ["formers"] and contrast.produced_by == "human"
    assert contrast.carried_forward == {"original": True, "procedures_only": True}
    assert set(contrast.formed["original"]) == {contrast.mechanisms["original"]}
