from agentexp.model import UsageEvent
from agentexp.utilization import utility, utility_gain


def event(unit, family, outcome, applied, episode=None):
    return UsageEvent(
        task="t",
        episode_id=episode,
        task_family=family,
        retrieved=[unit],
        supplied=[unit] if applied else [],
        applied=[unit] if applied else [],
        outcome=outcome,
    )


def test_consultations_of_one_episode_count_once(store):
    for _ in range(3):
        store.put_usage(event("u", "f", "success", True, episode="ep1"))
    store.put_usage(event("u", "f", "failure", True, episode="ep2"))
    assert utility(store, "u").observations == 2


def test_gain_compares_within_task_families(store):
    # Hard family: applied 2/10, baseline 0/10. Easy family: applied 9/10, baseline 9/10.
    for family, w, o in (("hard", 2, 0), ("easy", 9, 9)):
        for i in range(10):
            store.put_usage(event("u", family, "success" if i < w else "failure", True))
            store.put_usage(event("u", family, "success" if i < o else "failure", False))
    gain = utility_gain(store, "u")
    assert gain.applied == 20 and gain.baseline == 20
    assert 0 < gain.gain < 0.2 and gain.stderr > 0


def test_families_without_a_baseline_are_not_compared(store):
    store.put_usage(event("u", "only-with", "success", True))
    store.put_usage(event("u", "only-without", "failure", False))
    gain = utility_gain(store, "u")
    assert gain.gain is None and gain.bounds(1.0)[1] == float("inf")
