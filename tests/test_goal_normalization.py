import json

import numpy as np
import pytest
from typer.testing import CliRunner

from agentexp import ExperienceLibrary, cli
from agentexp.llm.base import ScriptedLLM
from agentexp.model import Conditions, ExperienceUnit, Lesson, Review
from agentexp.organization.normalization import (
    _completion_pairs,
    _context_neighbors,
    _groups,
    _select_context_pairs,
)
from agentexp.store.base import IndexKey


class SameVector:
    name = "same"

    def embed(self, texts):
        return [[1.0, 0.0] for text in texts]


def test_context_recovers_reciprocal_alternative_and_respects_goal_floor():
    goals = np.array([[1.0, 0.0], [0.9, 0.43589], [0.65, 0.75993], [0.3, 0.95394]])
    contexts = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    pool = list(_context_neighbors(goals, contexts, 1, 0.55))
    assert (0, 2) in [(a, b) for a, b, *_ in pool]
    selected = _select_context_pairs(pool, ["one", "one", "two", "three"])
    assert (0, 1) in selected and (0, 2) in selected and (0, 3) not in selected
    assert (0, 2) not in _select_context_pairs(pool, ["one"] * 4)
    assert not list(_context_neighbors(goals[:1], contexts[:1], 1, 0.55))


def test_completion_respects_rejections_and_uses_only_explicit_matches():
    matrix = np.ones((4, 2))
    approved = {(0, 1): "ab", (0, 2): "ac", (0, 3): "ad"}
    scores = dict.fromkeys(approved, 0.8)
    scores[1, 2] = 0.95  # already considered and rejected
    assert set(_completion_pairs(matrix, matrix, scores, approved, 0.55)) == {(1, 3), (2, 3)}
    assert not _completion_pairs(matrix, matrix, scores, {(0, 1): "ab"}, 0.55)


def test_contextual_preview_confirms_missing_pair_before_merge(tmp_path):
    llm = ScriptedLLM([answers("ab", "ac"), answers(""), details([], [])])
    with ExperienceLibrary.open(tmp_path / "n.db", embedder=SameVector(), llm=llm) as lib:
        for uid, v in zip("abc", [[1, 0], [0.92, 0.392], [0.92, -0.392]], strict=True):
            seed(lib, uid, uid)
            lib.store.put_keys(
                uid,
                [
                    IndexKey(kind="goal", text=uid, vector=v),
                    IndexKey(kind="condition", text="Exporting images", vector=[1, 0]),
                ],
            )
        report = lib.normalize_goals(contextual=True, neighbors=1)
        assert (report.candidate_pairs, report.completion_pairs, report.accepted_pairs) == (3, 1, 2)
        assert len(report.groups) == 1 and len(report.groups[0].members) == 2
        assert not lib.decision_points()


def test_consensus_beats_isolated_edge_without_chaining(tmp_path):
    with ExperienceLibrary.open(tmp_path / "n.db") as lib:
        nodes = [[seed(lib, x, x)] for x in "abcd"]
        scores = {(0, 1): 0.81, (0, 2): 0.8, (0, 3): 0.8, (2, 3): 0.8}
        accepted = {(0, 1): "ab", (0, 2): "b", (0, 3): "b", (2, 3): "acd"}
        groups = _groups(nodes, scores, accepted, set(), prefer_consensus=True)
        assert [(g.goal, set(g.members)) for g in groups] == [("acd", set("acd"))]


def seed(lib, uid, goal, **kwargs):
    unit = ExperienceUnit(
        id=uid,
        title=uid,
        goal=goal,
        guidance=Lesson(text="Choose a suitable format."),
        conditions=Conditions(when="Exporting images"),
        status=kwargs.pop("status", "admitted"),
        **kwargs,
    )
    lib.store.put_unit(unit)
    lib.store.put_keys(
        uid,
        [
            IndexKey(kind="goal", text=goal, vector=[1.0, 0.0]),
            IndexKey(kind="task", text="image export", vector=[0.0, 1.0]),
        ],
    )
    return unit


def answers(*labels):
    return json.dumps(
        {"items": [{"ref": n, "shared_goal": label} for n, label in enumerate(labels, 1)]}
    )


def details(*values):
    return json.dumps(
        {"items": [{"ref": n, "details": value} for n, value in enumerate(values, 1)]}
    )


def test_cli_preview_then_apply_preserves_reviews_history_and_other_keys(tmp_path, monkeypatch):
    db = str(tmp_path / "test.db")
    embedder = SameVector()
    with ExperienceLibrary.open(db, embedder=embedder) as lib:
        a = seed(lib, "a", "PNG")
        seed(lib, "b", "JPEG")
        lib.store.set_meta("embedder", embedder.name)
        lib.store.put_review(
            Review(unit_id=a.id, unit_version=a.version, content_hash=a.content_hash(), score=4)
        )
        before = lib.store.keys("a")
    monkeypatch.setattr(
        cli, "_llm", lambda spec: ScriptedLLM([answers("image format"), details([], [])])
    )
    monkeypatch.setattr(cli, "_resolved", lambda db, spec: embedder)
    args = ["normalize-goals", "--db", db, "--llm", "scripted", "--embedder", "same"]
    preview = CliRunner().invoke(cli.app, args)
    assert preview.exit_code == 0, preview.output
    data = json.loads(preview.stdout)
    assert data["updated_units"] == 0
    assert data["proposed_updates"] == 2
    assert data["groups"] == [{"goal": "image format", "members": {"a": "PNG", "b": "JPEG"}}]
    with ExperienceLibrary.open(db, embedder=embedder) as lib:
        assert lib.get("a") == a
        assert lib.store.keys("a") == before
    applied = CliRunner().invoke(cli.app, [*args, "--unit-id", "a", "--unit-id", "b", "--apply"])
    assert applied.exit_code == 0, applied.output
    assert json.loads(applied.stdout)["updated_units"] == 2
    with ExperienceLibrary.open(db, embedder=embedder, llm=ScriptedLLM([])) as lib:
        assert lib.get("a").original_goal is None
        assert lib.get("b").original_goal is None
        assert lib.store.keys("a") == [
            IndexKey(kind="goal", text="image format", vector=[1.0, 0.0]),
            before[1],
        ]
        assert lib.review_of("a").score == 4
        assert lib.store.history("a")[-1].operation == "normalize_goal"
        assert lib.normalize_goals(dry_run=False).updated_units == 0
        lib.reindex()
        assert [k.text for k in lib.store.keys("a") if k.kind == "goal"] == ["image format"]


def test_requires_every_pair_and_respects_scope(tmp_path):
    llm = ScriptedLLM([answers("AB", "", "BC"), details([], [])])
    with ExperienceLibrary.open(tmp_path / "n.db", embedder=SameVector(), llm=llm) as lib:
        for uid in "abc":
            seed(lib, uid, uid.upper())
        seed(lib, "d", "D", project="other")
        seed(lib, "e", "E", granularity="step")
        seed(lib, "f", "F", status="candidate")
        seed(lib, "g", "")
        seed(lib, "h", "H")
        report = lib.normalize_goals(unit_ids=list("abacdefg"))
        assert (report.considered, report.candidate_pairs, report.accepted_pairs) == (5, 3, 2)
        assert [g.members for g in report.groups] == [{"a": "A", "b": "B"}]
        assert report.cost.embed_calls == 0
        assert lib.normalize_goals(limit=1).considered == 1


def test_preserve_anchors_and_reject_label_collisions(tmp_path):
    llm = ScriptedLLM([answers("D", "", ""), answers("new", "new", "new"), details([], [])])
    with ExperienceLibrary.open(tmp_path / "n.db", embedder=SameVector(), llm=llm) as lib:
        seed(lib, "a", "A", original_goal="old")
        seed(lib, "b", "B")
        seed(lib, "c", "C")
        seed(lib, "d", "D")
        assert not lib.normalize_goals(unit_ids=["b", "c", "d"]).groups
        seed(lib, "e", "C")
        report = lib.normalize_goals(unit_ids=["a", "b", "c", "e"], dry_run=False)
        assert report.updated_units == 2
        assert lib.get("a").original_goal is None
        assert lib.get("b").goal == "A"
        assert lib.get("c").goal == "C"


def test_retry_incomplete_judgments_and_fail_closed(tmp_path):
    llm = ScriptedLLM(
        [answers(), answers("format", "extra"), answers(), answers("format"), details([], [])]
    )
    with ExperienceLibrary.open(tmp_path / "n.db", embedder=SameVector(), llm=llm) as lib:
        a = seed(lib, "a", "PNG")
        seed(lib, "b", "JPEG")
        with pytest.raises(ValueError, match="incomplete"):
            lib.normalize_goals(dry_run=False)
        assert lib.get("a") == a
        report = lib.normalize_goals()
        assert report.cost.llm_calls == 3 and report.accepted_pairs == 1


def test_concurrent_change_rolls_back_earlier_writes(tmp_path):
    def judge(prompt):
        if "original" in json.loads(prompt)[0]:
            return details([], [])
        lib.store.update_unit(
            b.model_copy(update={"title": "changed"}), operation="edit", reason="concurrent edit"
        )
        return answers("format")

    with ExperienceLibrary.open(
        tmp_path / "n.db", embedder=SameVector(), llm=ScriptedLLM(judge)
    ) as lib:
        a = seed(lib, "a", "PNG")
        b = seed(lib, "b", "JPEG")
        before = lib.store.keys("a")
        with pytest.raises(ValueError, match="changed during normalization"):
            lib.normalize_goals(dry_run=False)
        assert lib.get("a") == a
        assert lib.store.keys("a") == before
        assert lib.get("b").title == "changed"


def test_no_match_below_threshold_and_bad_new_vector_never_written(tmp_path):
    class WrongDimension(SameVector):
        def embed(self, texts):
            return [[1.0] for text in texts]

    llm = ScriptedLLM([answers("format"), details([], [])])
    with ExperienceLibrary.open(tmp_path / "n.db", embedder=WrongDimension(), llm=llm) as lib:
        a = seed(lib, "a", "PNG")
        seed(lib, "b", "JPEG")
        lib.store.put_keys("b", [IndexKey(kind="goal", text="JPEG", vector=[0.0, 1.0])])
        assert lib.normalize_goals().candidate_pairs == 0
        assert not llm.calls
        with pytest.raises(ValueError, match="invalid embedding"):
            lib.normalize_goals(dry_run=False, min_similarity=0)
        assert lib.get("a") == a


def test_specific_context_is_optional_and_uses_one_condition_key(tmp_path):
    from agentexp.model import Condition

    llm = ScriptedLLM([answers("format"), details(["night scenes", "images", "indoors"], [])])
    with ExperienceLibrary.open(tmp_path / "n.db", embedder=SameVector(), llm=llm) as lib:
        a = seed(lib, "a", "images indoors night scenes format")
        seed(lib, "b", "JPEG")
        conditions = Conditions(
            when="Exporting images",
            items=[Condition(kind="task", statement="indoors", excludes=True, key="fact:indoors")],
        )
        a = lib.store.update_unit(a.model_copy(update={"conditions": conditions}), operation="edit")
        lib.store.put_review(
            Review(unit_id=a.id, unit_version=a.version, content_hash=a.content_hash(), score=4)
        )
        report = lib.normalize_goals(dry_run=False)
        assert report.condition_details == {"a": ["night scenes"]}
        assert report.updated_units == 2
        revised = lib.get("a")
        assert revised.conditions.when == conditions.when
        assert revised.conditions.items == [
            *conditions.items,
            Condition(kind="task", statement="night scenes", essential=False),
        ]
        assert revised.original_goal is None
        assert lib.review_of("a") is None
        assert len(lib.store.reviews("a")) == 1
        for rebuild in (False, True):
            if rebuild:
                lib.reindex()
            keys = lib.store.keys("a")
            assert [k.text for k in keys if k.kind == "goal"] == ["format"]
            assert [k.text for k in keys if k.kind == "condition"] == [
                "Exporting images; night scenes"
            ]
            assert not lib.store.search_lexical("indoors")
            assert lib.store.search_lexical("night")[0][0] == "a"


def test_migration_previews_then_removes_legacy_keys_without_regrouping(tmp_path):
    llm = ScriptedLLM([details(["satellite"]), details(["satellite"])])
    with ExperienceLibrary.open(tmp_path / "n.db", embedder=SameVector(), llm=llm) as lib:
        store = lib.store
        a = seed(lib, "a", "format", original_goal="satellite format")
        seed(lib, "b", "format")
        point = store.bind_decision_point("a", store.keys("a")[0])
        # Simulate a file written before local alias keys were retired.
        store._replace_keys("a", [IndexKey(kind="goal", text=a.original_goal, vector=[1.0, 0.0])])
        assert lib.normalize_goals(migrate_aliases_only=True).proposed_updates == 1
        assert lib.get("a") == a and len(store.keys("a")) == 2
        report = lib.normalize_goals(dry_run=False, migrate_aliases_only=True)
        assert report.updated_units == 1 and report.candidate_pairs == 0 and report.considered == 1
        assert store.decision_point_for("a") == point and not store.decision_point_for("b")
        assert lib.get("a").original_goal is None
        assert [k.kind for k in store.keys("a")] == ["goal", "condition"]
        assert store._conn.execute(
            "SELECT count(*) FROM keys_fts WHERE unit_id='a' AND kind='goal'"
        ).fetchone() == (0,)
        assert lib.normalize_goals(dry_run=False, migrate_aliases_only=True).updated_units == 0
        assert len(llm.calls) == 2


def test_ungrounded_details_fail_without_deleting_legacy_alias(tmp_path):
    llm = ScriptedLLM([details(["invented"]), details(["invented"])])
    with ExperienceLibrary.open(tmp_path / "n.db", embedder=SameVector(), llm=llm) as lib:
        a = seed(lib, "a", "format", original_goal="photo format")
        before = lib.store.keys("a")
        with pytest.raises(ValueError, match="invalid applicability"):
            lib.normalize_goals(migrate_aliases_only=True, dry_run=False)
        assert lib.get("a") == a and lib.store.keys("a") == before
        assert not lib.decision_points()
