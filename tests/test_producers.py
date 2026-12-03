"""Units record the models whose episodes they were formed from (provenance)."""

from helpers import EMBEDDER, admit, env_check_lesson

from agentexp import ExperienceLibrary
from agentexp.maintenance import Maintainer
from agentexp.model import UsageEvent


def test_formation_records_producers_and_absorption_merges_them(store, repair_trajectory):
    lib = ExperienceLibrary.open(":memory:")
    formed = lib.form(repair_trajectory)
    assert formed.units and all(u.producers == ["claude-sonnet-5-5"] for u in formed.units)

    store.put_trajectory(repair_trajectory)
    kept = admit(store, env_check_lesson(repair_trajectory.id).model_copy(update={"producers": ["a"]}))
    second = repair_trajectory.model_copy(update={"id": "traj_second"})
    store.put_trajectory(second)
    store.put_unit(env_check_lesson(second.id).model_copy(update={"producers": ["b"]}), operation="propose")
    Maintainer(store, EMBEDDER).maintain()
    assert store.get_unit(kept.id).producers == ["a", "b"]



def test_usage_events_recorded_with_a_role_still_load():
    event = UsageEvent.model_validate({"task": "t", "role": "coder"})
    assert "role" not in event.model_dump()
