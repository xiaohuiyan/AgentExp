"""Theory learning: experience learned by reading an article or paper, offline."""

import json

import pytest
from helpers import env_check_lesson

from agentexp import ExperienceLibrary
from agentexp.formation import DocumentFormer, FormationContext, form
from agentexp.io import documents
from agentexp.io.documents import (
    DocumentError,
    fetch_url,
    read_bytes,
    read_html,
    read_text,
    segment,
    to_trajectory,
)
from agentexp.llm.base import ScriptedLLM
from agentexp.model import ExperienceUnit, parse_source_time

ARTICLE = """# Repairing Python test failures

## Missing dependencies

When a test run fails with ModuleNotFoundError, the package is usually declared but not
installed. Read the project's dependency list before changing any code.

Installing the project in editable mode installs every declared dependency at once.

## Flaky tests

Rerun a failing test in isolation before concluding that it is flaky.
"""

LESSON = {
    "goal": "Diagnose Python test ModuleNotFoundError failures",
    "text": "On ModuleNotFoundError in tests, read the declared dependencies before editing code.",
    "analysis": "A ModuleNotFoundError usually means a declared package is not installed.",
    "decision_guide": "Check pyproject.toml first; if the package is listed there, install dependencies instead of editing code.",
    "when": "A Python test run fails with ModuleNotFoundError",
    "conditions": [{"kind": "task", "statement": "Python project with declared dependencies"}],
    "scope": "Python projects that declare dependencies in pyproject.toml",
    "evidence_spans": [[0, 0]],
    "quote": "Read the project's dependency list before changing any code.",
}
PROCEDURE = {
    "goal": "Restore declared Python project dependencies",
    "name": "install_declared_dependencies",
    "steps": ["read pyproject.toml", "run pip install -e ."],
    "analysis": "Editable install restores all declared project dependencies in one step.",
    "decision_guide": "Use editable install when transitive packages are missing; rerun tests to verify.",
    "when": "Declared dependencies are missing from the environment",
    "conditions": [
        {"kind": "permission", "statement": "may install", "key": "permission:write_env"}
    ],
    "scope": "Python projects",
    "evidence_spans": [[0, 0]],
    "quote": "installs every declared dependency at once",
}


CRITERIA = ["evidential_support", "actionability", "applicability", "reasoning", "generality"]


def review_of(scores=(5, 4, 4, 2, 3), feedback="Grounded and actionable; add when not to do it."):
    return {
        "scores": [
            {"criterion": c, "score": s, "comment": f"{c} comment"}
            for c, s in zip(CRITERIA, scores, strict=False)
        ],
        "feedback": feedback,
    }


def reader(lessons=(LESSON,), procedures=(PROCEDURE,), review=None):
    """Answers reading prompts with the items and review prompts with ``review``."""
    review = review_of() if review is None else review

    def respond(prompt: str) -> str:
        if prompt.startswith("You review"):
            return review if isinstance(review, str) else json.dumps(review)
        return json.dumps({"lessons": list(lessons), "procedures": list(procedures)})

    return ScriptedLLM(respond)


# --- reading and segmenting -------------------------------------------------------------------


def test_passages_keep_their_section_path():
    passages = segment(ARTICLE)
    assert [path for path, _ in passages] == [
        "Repairing Python test failures > Missing dependencies",
        "Repairing Python test failures > Flaky tests",
    ]
    assert "editable mode" in passages[0][1]


def test_long_paragraphs_are_split_near_the_limit():
    text = " ".join(f"Sentence number {i} says something." for i in range(200))
    passages = segment(text, max_chars=300)
    assert len(passages) > 10 and all(len(p) <= 300 for _, p in passages)


def test_long_chinese_paragraphs_are_split_at_sentence_ends():
    text = "这是一句比较长的中文句子，用来测试分段。" * 40  # no space after the full stops
    passages = segment(text, max_chars=290)
    assert len(passages) > 1 and all(len(p) <= 290 for _, p in passages)
    assert all(p.endswith("。") for _, p in passages)
    assert "".join(p for _, p in passages) == text


def test_reading_trajectory_has_one_step_per_passage():
    doc = read_text(ARTICLE, source="notes.md")
    assert doc.kind == "markdown" and doc.title == "Repairing Python test failures"
    trajectory = to_trajectory(doc, task_family="python-test-repair")
    assert len(trajectory.steps) == 2 and trajectory.outcome == "unknown"
    assert documents.is_reading(trajectory)
    assert documents.document_info(trajectory)["source"] == "notes.md"
    assert trajectory.steps[1].action.endswith("¶1")


def test_empty_documents_are_refused():
    with pytest.raises(DocumentError):
        read_text("   \n ")


def test_html_drops_scripts_and_navigation_and_keeps_headings():
    html = """<html><head><title>Guide</title><script>var x=1;</script></head><body>
    <nav>Home | About</nav><h2>Setup</h2><p>Install the  declared
    dependencies first.</p></body></html>"""
    doc = read_html(html)
    assert doc.title == "Guide"
    assert "var x" not in doc.text and "Home" not in doc.text
    assert segment(doc.text) == [("Setup", "Install the declared dependencies first.")]


def test_pdf_text_is_extracted():
    pypdf = pytest.importorskip("pypdf")
    from io import BytesIO

    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_metadata({"/Title": "Empty paper"})
    buffer = BytesIO()
    writer.write(buffer)
    with pytest.raises(DocumentError, match="no extractable text"):
        read_bytes(buffer.getvalue(), "paper.pdf")


def test_uploaded_text_files_are_decoded():
    doc = read_bytes(ARTICLE.encode("utf-8"), "guide.md")
    assert doc.source == "guide.md" and doc.kind == "markdown"


class _Response:
    def __init__(self, body: bytes, content_type: str):
        self.body, self.headers = body, {"Content-Type": content_type}

    def read(self, n=-1):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_urls_must_be_http_and_arxiv_abstracts_fetch_the_pdf(monkeypatch):
    with pytest.raises(DocumentError, match="http"):
        fetch_url("file:///etc/passwd")
    seen = []

    def urlopen(request, timeout):
        seen.append(request.full_url)
        return _Response(b"<html><title>T</title><body><p>Body text here.</p></body></html>",
                         "text/html; charset=utf-8")

    monkeypatch.setattr(documents.urllib.request, "urlopen", urlopen)
    doc = fetch_url("https://arxiv.org/abs/2401.00001v2")
    assert seen == ["https://arxiv.org/pdf/2401.00001v2"]
    assert doc.kind == "html" and doc.source == "https://arxiv.org/abs/2401.00001v2"


# --- the former -------------------------------------------------------------------------------


def test_former_cites_passages_and_quotes_them():
    trajectory = to_trajectory(read_text(ARTICLE))
    result = form(trajectory, [DocumentFormer(reader())], FormationContext())
    assert not result.rejected and len(result.units) == 2
    lesson, procedure = result.units
    assert lesson.form == "semantic" and procedure.form == "procedural"
    for unit in result.units:
        assert unit.status == "candidate" and unit.origin == "imported"
        assert unit.source == "doc:Repairing Python test failures"
        assert all(e.derived and e.trajectory_id == trajectory.id for e in unit.evidence)
        assert unit.reliability.label_source is None
        assert "not yet observed" in unit.reliability.notes


def test_items_carry_analysis_and_optional_decision_guide_for_documents():
    guided = {
        **LESSON,
        "analysis": "A ModuleNotFoundError usually means a declared package is not installed.",
        "decision_guide": "Check pyproject.toml first; if declared, install before editing code.",
    }
    reworded = {**guided, "analysis": "The same problem, explained differently."}
    single_path_proc = {**PROCEDURE, "analysis": "Installs everything.", "decision_guide": ""}
    llm = reader([guided, reworded], [single_path_proc])
    trajectory = to_trajectory(read_text(ARTICLE))
    result = form(trajectory, [DocumentFormer(llm)], FormationContext())
    lesson, procedure = result.units
    assert lesson.guidance.analysis == guided["analysis"]
    assert lesson.guidance.decision_guide == guided["decision_guide"]
    assert f"How to decide: {guided['decision_guide']}" in lesson.guidance_text()
    assert procedure.guidance.analysis == "Installs everything."
    assert procedure.guidance.decision_guide == ""
    assert "How to decide:" not in procedure.guidance_text()
    system = llm.calls[0].system or ""
    assert '"analysis"' in system and '"decision_guide"' in system
    assert "For procedures only" in system
    assert system.count('Normalize each "goal"') == 1
    schema_json = system.split("JSON schema:")[1]
    assert '"decision_guide":' in schema_json
    assert '"reasoning":' not in schema_json

    # Skills also use decision_guide in their schema and render it as "How to decide:".
    skill_traj = to_trajectory(read_text(ARTICLE))
    skill_traj.environment["document"]["kind"] = "skill"
    skill_llm = reader([guided], [])
    skill_res = form(skill_traj, [DocumentFormer(skill_llm)], FormationContext())
    assert len(skill_res.units) == 1
    assert (skill_llm.calls[0].system or "").count('Normalize each "goal"') == 1
    assert skill_res.units[0].guidance.decision_guide == guided["decision_guide"]
    assert "How to decide: Check pyproject.toml" in skill_res.units[0].guidance_text()


def test_items_state_the_scope_of_their_evidence_and_reported_limitations():
    limited = {
        **LESSON,
        "conditions": [
            {"kind": "environment", "statement": "the package is vendored", "excludes": True}
        ],
    }
    unscoped = {**LESSON, "text": "Another lesson.", "scope": "  "}
    llm = reader([limited, unscoped], [])
    trajectory = to_trajectory(read_text(ARTICLE))
    result = form(trajectory, [DocumentFormer(llm, language="en")], FormationContext())
    assert [r for _, r in result.rejected] == ["states no evidence scope"]
    (unit,) = result.units
    exclusion, scope = unit.conditions.items
    assert exclusion.excludes and exclusion.essential
    assert scope.statement == (
        "the setting resembles the one the evidence comes from: "
        "Python projects that declare dependencies in pyproject.toml"
    )
    assert not scope.essential and scope.key is None and not scope.excludes
    system = llm.calls[0].system or ""
    assert '"scope"' in system and "limitation" in system
    zh = form(trajectory, [DocumentFormer(reader([LESSON], []))], FormationContext()).units
    assert zh[0].conditions.items[-1].statement.startswith("任务场景接近证据来源：")


def test_a_skill_needs_no_evidence_scope():
    trajectory = to_trajectory(read_text(ARTICLE))
    trajectory.environment["document"]["kind"] = "skill"
    unscoped = {**LESSON, "scope": ""}
    result = form(trajectory, [DocumentFormer(reader([unscoped], []))], FormationContext())
    assert not result.rejected and len(result.units) == 1
    assert len(result.units[0].conditions.items) == 1  # no scope condition added


def test_a_single_span_written_without_its_list_is_read_as_one_span():
    flat = {**LESSON, "evidence_spans": [0, 0]}
    trajectory = to_trajectory(read_text(ARTICLE))
    result = form(trajectory, [DocumentFormer(reader([flat], []))], FormationContext())
    assert [e.step_span for e in result.units[0].evidence] == [(0, 0)]
    three = {**LESSON, "evidence_spans": [0, 0, 1]}
    result = form(trajectory, [DocumentFormer(reader([three], []))], FormationContext())
    assert not result.units and result.errors


def test_a_quote_not_in_the_cited_passage_is_rejected():
    invented = {**LESSON, "quote": "Always pin every dependency to an exact version."}
    wrong_passage = {**LESSON, "text": "Another lesson.", "evidence_spans": [[1, 1]]}
    trajectory = to_trajectory(read_text(ARTICLE))
    result = form(
        trajectory, [DocumentFormer(reader([invented, wrong_passage], []))], FormationContext()
    )
    assert not result.units
    assert [r for _, r in result.rejected] == ["the quote is not in the cited passages"] * 2


def test_spans_outside_the_document_fail_the_formation_check():
    trajectory = to_trajectory(read_text(ARTICLE))
    outside = {**LESSON, "evidence_spans": [[5, 7]]}
    result = form(trajectory, [DocumentFormer(reader([outside], []))], FormationContext())
    assert not result.units and "not in trajectory" in result.rejected[0][1]


def test_malformed_output_yields_nothing():
    trajectory = to_trajectory(read_text(ARTICLE))
    result = form(trajectory, [DocumentFormer(ScriptedLLM(lambda p: "no"))], FormationContext())
    assert not result.units and result.errors


def test_windows_are_read_separately_and_duplicates_dropped():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 200 for i in range(12))
    trajectory = to_trajectory(read_text(text, title="Long"), max_chars=1200)
    llm = reader([{**LESSON, "quote": "word word word", "evidence_spans": [[0, 0]]}], [])
    former = DocumentFormer(llm, window_chars=3000, max_units=5)
    assert len(former.windows(trajectory)) > 1
    result = form(trajectory, [former], FormationContext())
    assert len(llm.calls) == len(former.windows(trajectory))
    assert len(result.units) == 1


def test_a_short_document_may_yield_all_of_max_units():
    lessons = [{**LESSON, "text": f"Lesson number {i}."} for i in range(8)]
    llm = reader(lessons, [])
    trajectory = to_trajectory(read_text(ARTICLE))
    former = DocumentFormer(llm, max_units=7)
    assert len(former.windows(trajectory)) == 1
    result = form(trajectory, [former], FormationContext())
    assert len(result.units) == 7
    assert "at most 7 items" in llm.calls[0].prompt


def test_every_window_gets_a_share_and_unused_room_passes_on():
    assert DocumentFormer.quota(12, 1) == 12
    assert DocumentFormer.quota(40, 11) == 4
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 200 for i in range(12))
    trajectory = to_trajectory(read_text(text, title="Long"), max_chars=1200)
    asked = []

    def answer(prompt):
        asked.append(int(prompt.split("Return at most ")[1].split()[0]))
        return json.dumps({"lessons": [], "procedures": []})  # nothing: room passes on

    former = DocumentFormer(ScriptedLLM(answer), window_chars=3000, max_units=6)
    form(trajectory, [former], FormationContext())
    assert len(asked) == len(former.windows(trajectory)) > 3
    assert asked[-1] == 6 and asked[0] == -(-6 // len(asked))


# --- publication time ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2024", "2024"),
        ("2024-3", "2024-03"),
        ("2024/03/15", "2024-03-15"),
        ("2024年3月5日", "2024-03-05"),
        ("2024-03-15T08:00:00Z", "2024-03-15"),
        ("2024-02-30", None),
        ("March 2024", None),
        ("", None),
    ],
)
def test_source_time_is_kept_as_precise_as_stated(raw, expected):
    assert parse_source_time(raw) == expected


def test_a_unit_refuses_a_source_time_that_is_not_a_date():
    data = env_check_lesson("traj_1").model_dump()
    assert ExperienceUnit.model_validate({**data, "source_time": "2023-7"}).source_time == "2023-07"
    assert ExperienceUnit.model_validate({**data, "source_time": ""}).source_time is None
    with pytest.raises(ValueError):
        ExperienceUnit.model_validate({**data, "source_time": "yesterday"})


def test_publication_time_comes_from_the_caller_metadata_or_arxiv_id():
    assert read_text(ARTICLE).published is None
    assert read_text(ARTICLE, published="2022-05").published == "2022-05"
    with pytest.raises(DocumentError):
        read_text(ARTICLE, published="soon")
    page = (
        '<html><head><title>T</title><meta name="citation_publication_date" content="2021/06/30">'
        '<meta property="article:modified_time" content="2025-01-01"></head>'
        "<body><p>Some practice worth reading.</p></body></html>"
    )
    assert read_html(page).published == "2021-06-30"
    assert read_html(page, published="2020").published == "2020"  # the caller's wins
    ld = '<script type="application/ld+json">{"datePublished": "2019-11-02"}</script><p>Hi.</p>'
    assert read_html(ld).published == "2019-11-02"
    assert read_html("<p>No date anywhere.</p>").published is None
    assert read_text(ARTICLE, source="https://arxiv.org/abs/2401.01234v2").published == "2024-01"
    assert read_bytes(ARTICLE.encode(), "2310.06770.md").published == "2023-10"
    assert read_bytes(ARTICLE.encode(), "notes-1234.5678.md").published is None
    assert documents.arxiv_published("https://arxiv.org/abs/hep-th/9901001") == "1999-01"


def test_units_carry_the_documents_publication_time():
    trajectory = to_trajectory(read_text(ARTICLE, published="2023-09-14"))
    assert trajectory.environment["document"]["published"] == "2023-09-14"
    llm = reader()
    result = form(trajectory, [DocumentFormer(llm)], FormationContext())
    assert {u.source_time for u in result.units} == {"2023-09-14"}
    assert 'Also give "published"' not in (llm.calls[0].system or "")  # known: the model is not asked


def test_a_date_stated_in_the_text_is_taken_only_if_written_there():
    dated = ARTICLE + "\nPublished: 12 March 2024\n"

    def stating(published):
        def respond(prompt: str) -> str:
            return json.dumps({"lessons": [LESSON], "procedures": [], "published": published})

        return ScriptedLLM(respond)

    llm = stating("2024-03-12")
    result = form(to_trajectory(read_text(dated)), [DocumentFormer(llm)], FormationContext())
    assert 'Also give "published"' in (llm.calls[0].system or "")
    assert [u.source_time for u in result.units] == ["2024-03-12"]
    guessed = form(
        to_trajectory(read_text(ARTICLE)), [DocumentFormer(stating("2021"))], FormationContext()
    )
    assert [u.source_time for u in guessed.units] == [None]  # 2021 is not in the passages


def test_paper_ids_imply_a_publication_time():
    name = documents.published_from_name
    assert name("papers/ACL26/Findings/2026.findings-acl.1.md") == "2026"  # year only
    assert name("D:\\papers\\2024.acl-long.12.pdf") == "2024"
    assert name("https://aclanthology.org/2024.emnlp-main.5.pdf") == "2024"
    assert name("https://aclanthology.org/P19-1001/") == "2019"
    assert name("P19-1001.pdf") == "2019"
    assert name("notes/D18-1234 draft.md") is None  # not named by the id alone
    assert name("2024.notes.v2.md") is None
    assert name(None, "x", "https://arxiv.org/abs/2401.00001") == "2024-01"


def test_backfill_dates_existing_document_units_with_history():
    lib = ExperienceLibrary.open(":memory:", llm=reader())
    named = read_text(ARTICLE, source="papers/ACL26/2026.findings-acl.7.md")
    plain = read_text(ARTICLE.replace("Repairing", "Fixing"), source="notes.md")
    units = [
        *lib.learn_from_document(named, review=False).units,
        *lib.learn_from_document(plain, review=False).units,
    ]
    for unit in units:  # as stored before source_time was recorded
        lib.store.put_unit(unit.model_copy(update={"source_time": None}))
    dated = {u.id for u in units if u.source == "doc:Repairing Python test failures"}
    preview = lib.backfill_source_times(dry_run=True)
    assert {uid for uid, _ in preview} == dated and {t for _, t in preview} == {"2026"}
    assert all(lib.get(uid).source_time is None for uid in dated)  # a dry run changes nothing
    assert lib.backfill_source_times() == preview
    for unit in units:
        stored = lib.get(unit.id)
        assert stored.source_time == ("2026" if unit.id in dated else None)
    uid = next(iter(dated))
    last = lib.store.history(uid)[-1]
    assert last.operation == "source_time" and last.version == lib.get(uid).version
    assert lib.rollback(uid, last.version - 1).source_time is None
    assert lib.backfill_source_times(dry_run=True) == [(uid, "2026")]


def test_backfill_venues_date_a_collection_and_replace_what_ids_gave():
    lib = ExperienceLibrary.open(":memory:", llm=reader())
    acl = read_text(ARTICLE, source="D:\\papers\\ACL26\\Findings\\2026.findings-acl.7.md")
    other = read_text(ARTICLE.replace("Repairing", "Fixing"), source="papers/EMNLP-2026/x.md")
    acl_units = lib.learn_from_document(acl, review=False).units
    other_units = lib.learn_from_document(other, review=False).units
    lib.backfill_source_times()
    assert {lib.get(u.id).source_time for u in acl_units} == {"2026"}
    venues = {"acl26": "2026-01-05", "EMNLP-2026": "2026-05-25"}
    found = dict(lib.backfill_source_times(venues=venues))
    assert {found[u.id] for u in acl_units} == {"2026-01-05"}
    assert {found[u.id] for u in other_units} == {"2026-05-25"}
    assert lib.backfill_source_times(venues=venues) == []  # already set: nothing to do
    with pytest.raises(ValueError):
        lib.backfill_source_times(venues={"ACL26": "January"})


def test_a_skill_has_no_publication_time():
    trajectory = to_trajectory(documents.Document(title="s", text=ARTICLE, kind="skill"))
    llm = reader()
    result = form(trajectory, [DocumentFormer(llm)], FormationContext())
    assert all(u.source_time is None for u in result.units)
    assert 'Also give "published"' not in (llm.calls[0].system or "")


# --- the library ------------------------------------------------------------------------------


def test_library_learns_from_a_document_and_admits_it_as_unobserved():
    lib = ExperienceLibrary.open(":memory:", llm=reader())
    result = lib.learn_from_document(read_text(ARTICLE), task_family="python-test-repair")
    assert result.source is not None and lib.store.get_trajectory(result.source.id)
    assert all(u.mechanism_id == lib.mechanism.id for u in result.units)
    costs = lib.costs()
    assert costs["formation"].llm_calls == 1  # one reading window
    assert costs["evaluation"].llm_calls == 2  # two reviews, counted as evaluation
    plan = lib.maintain(result.units, sweep=False)
    admitted = [d for d in plan.decisions if d.operation == "admit"]
    assert len(admitted) == 2
    assert all("not yet observed in execution" in d.reason for d in admitted)


def test_units_are_keyed_by_section_not_by_document_title():
    lib = ExperienceLibrary.open(":memory:", llm=reader())
    result = lib.learn_from_document(read_text(ARTICLE))
    lib.maintain(result.units, sweep=False)
    for unit in result.units:
        goals = [k.text for k in lib.store.keys(unit.id) if k.kind == "goal"]
        tasks = [k.text for k in lib.store.keys(unit.id) if k.kind == "task"]
        assert goals == [unit.goal]
        assert tasks == ["Missing dependencies"]
    assert documents.passage_section(result.source, 1) == "Flaky tests"


def test_reading_trajectories_are_not_history_for_trajectory_formers(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:", llm=reader())
    lib.learn_from_document(read_text(ARTICLE), task_family=repair_trajectory.task_family)
    seen = []

    class Spy:
        name = "spy"

        def form(self, trajectory, context):
            seen.extend(context.history)
            from agentexp.formation import FormationResult

            return FormationResult()

    lib.formers = [Spy()]
    lib.form(repair_trajectory)
    assert not any(documents.is_reading(t) for t in seen)


def test_invalidating_the_document_withdraws_what_was_learned():
    lib = ExperienceLibrary.open(":memory:", llm=reader())
    result = lib.learn_from_document(read_text(ARTICLE))
    lib.maintain(result.units, sweep=False)
    lib.invalidate(result.source.id, "retracted paper")
    assert {lib.get(u.id).status for u in result.units} == {"retired"}


def test_learning_needs_a_model_and_a_bounded_document():
    with pytest.raises(ValueError, match="needs an LLM"):
        ExperienceLibrary.open(":memory:").learn_from_document(read_text(ARTICLE))
    lib = ExperienceLibrary.open(":memory:", llm=reader())
    long = read_text("\n\n".join("word " * 200 for _ in range(700)), title="Huge")
    with pytest.raises(DocumentError, match="model calls") as refused:
        lib.learn_from_document(long)
    needed = int(str(refused.value).split("needs ")[1].split()[0])
    assert f"at least {needed}" in str(refused.value)
    assert lib.learn_from_document(long, max_windows=needed, review=False).source is not None


# --- review -----------------------------------------------------------------------------------


def test_each_candidate_is_reviewed_with_scores_and_feedback():
    llm = reader()
    lib = ExperienceLibrary.open(":memory:", llm=llm)
    result = lib.learn_from_document(read_text(ARTICLE))
    assert len(result.units) == 2 and not result.errors
    for unit in result.units:
        review = lib.review_of(unit.id)
        assert review is not None and review.reviewer == "scripted"
        assert [c.criterion for c in review.criteria] == list(CRITERIA)
        assert review.score == 3.6
        assert "add when not to do it" in review.feedback
        stored = lib.get(unit.id)  # advisory: the unit is as formed
        assert stored.status == "candidate" and stored.version == unit.version
    review_calls = [c for c in llm.calls if c.prompt.startswith("You review")]
    assert len(review_calls) == 2
    assert "Read the project's dependency list" in review_calls[0].prompt  # the cited passage
    assert "evidential_support" in (review_calls[0].system or "") and "feedback" in (
        review_calls[0].system or ""
    )


def test_rejected_candidates_are_not_reviewed():
    invented = {**LESSON, "quote": "Always pin every dependency to an exact version."}
    llm = reader([invented], [])
    lib = ExperienceLibrary.open(":memory:", llm=llm)
    result = lib.learn_from_document(read_text(ARTICLE))
    assert not result.units and result.rejected
    assert not any(c.prompt.startswith("You review") for c in llm.calls)


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        review_of(scores=(5, 4, 4)),  # a criterion missing
        {**review_of(), "feedback": "  "},
        {"scores": [{"criterion": c, "score": 9} for c in CRITERIA], "feedback": "x"},
    ],
)
def test_an_invalid_review_leaves_the_unit_unreviewed(bad):
    lib = ExperienceLibrary.open(":memory:", llm=reader(review=bad))
    result = lib.learn_from_document(read_text(ARTICLE))
    assert len(result.units) == 2
    assert all(lib.review_of(u.id) is None for u in result.units)
    assert len([e for e in result.errors if e.startswith("review:")]) == 2


def test_review_can_be_turned_off():
    llm = reader()
    lib = ExperienceLibrary.open(":memory:", llm=llm)
    result = lib.learn_from_document(read_text(ARTICLE), review=False)
    assert all(lib.review_of(u.id) is None for u in result.units) and len(llm.calls) == 1


# --- batch directory learning -----------------------------------------------------------------


def _minimal_pdf(text: str) -> bytes:
    """Build a tiny valid single-page PDF with extractable ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("ascii")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n",
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
        + stream
        + b"\nendstream endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(out)


def test_discover_documents_filters_extensions_and_hidden(tmp_path):
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "b.md").write_text("# title\nbody", encoding="utf-8")
    (tmp_path / "c.html").write_text("<html><body><p>hi</p></body></html>", encoding="utf-8")
    (tmp_path / "d.pdf").write_bytes(_minimal_pdf("Read the project dependency list first."))
    (tmp_path / "ignore.py").write_text("x = 1", encoding="utf-8")
    (tmp_path / ".secret.md").write_text("# secret", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "nested.htm").write_text("<p>nested</p>", encoding="utf-8")
    hidden = tmp_path / ".git"
    hidden.mkdir()
    (hidden / "notes.md").write_text("hidden", encoding="utf-8")

    found_recursive = documents.discover_documents(tmp_path, recursive=True)
    assert [p.name for p in found_recursive] == ["a.txt", "b.md", "c.html", "d.pdf", "nested.htm"]

    found_flat = documents.discover_documents(tmp_path, recursive=False)
    assert [p.name for p in found_flat] == ["a.txt", "b.md", "c.html", "d.pdf"]

    with pytest.raises(DocumentError, match="does not exist"):
        documents.discover_documents(tmp_path / "missing")


def test_learn_from_directory_concurrent_extract_review_and_admit(tmp_path):
    import threading
    import time

    (tmp_path / "01.txt").write_text(
        "Read the project's dependency list before changing any code.", encoding="utf-8"
    )
    (tmp_path / "02.md").write_text(ARTICLE, encoding="utf-8")
    (tmp_path / "03.html").write_text(
        "<html><head><title>HTML Guide</title></head><body><p>"
        "Read the project's dependency list before changing any code."
        "</p></body></html>",
        encoding="utf-8",
    )
    (tmp_path / "04.pdf").write_bytes(
        _minimal_pdf("Read the project's dependency list before changing any code.")
    )
    (tmp_path / "05_empty.txt").write_text("   \n ", encoding="utf-8")

    active = 0
    peak = 0
    counter_lock = threading.Lock()

    def respond(prompt: str) -> str:
        nonlocal active, peak
        with counter_lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.03)
        try:
            if prompt.startswith("You review"):
                return json.dumps(review_of())
            # Give each document a distinct lesson text so consolidation does not merge all into 1.
            title_line = next(
                (line for line in prompt.splitlines() if line.startswith("Document:")), "Document: x"
            )
            item = {
                **LESSON,
                "text": f"Check declared dependencies first ({title_line}).",
            }
            return json.dumps({"lessons": [item], "procedures": []})
        finally:
            with counter_lock:
                active -= 1

    llm = ScriptedLLM(respond)
    lib = ExperienceLibrary.open(":memory:", llm=llm)
    stages: list[tuple[str, int, int]] = []
    batch = lib.learn_from_directory(
        tmp_path,
        max_concurrency=3,
        review=True,
        maintain=True,
        progress=lambda s, d, t: stages.append((s, d, t)),
    )

    assert batch.total_files == 5
    assert batch.succeeded == 4
    assert batch.failed == 1
    assert batch.skipped == 0
    assert any(item.path.endswith("05_empty.txt") and item.error for item in batch.items)
    assert len(batch.units) == 4
    assert peak >= 2 and peak <= 3
    assert batch.plan is not None
    assert all(lib.review_of(u.id) is not None for u in batch.units)
    assert any(lib.get(u.id).status == "admitted" for u in batch.units)
    assert batch.formation_cost.llm_calls == 4
    assert batch.evaluation_cost.llm_calls == 4
    assert any(s == "read" for s, _, _ in stages)
    assert any(s == "review" for s, _, _ in stages)
    assert any(s == "admit" for s, _, _ in stages)

    # Re-running with skip_existing=True skips the 4 already-learned files.
    second = lib.learn_from_directory(tmp_path, skip_existing=True, max_concurrency=2)
    assert second.skipped == 4
    assert second.failed == 1


def test_openai_compat_last_usage_is_thread_local():
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from agentexp.cost import meter
    from agentexp.llm.base import complete
    from agentexp.llm.openai_compat import OpenAICompatLLM

    barrier = threading.Barrier(2)

    class FakeCompletions:
        def create(self, *, model, messages, max_tokens):
            prompt = messages[-1]["content"]
            tokens = 100 if prompt == "A" else 250
            barrier.wait(timeout=2)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
                usage=SimpleNamespace(prompt_tokens=tokens, completion_tokens=10),
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    llm = OpenAICompatLLM("test-model", client=client)

    def run(tag: str) -> int:
        with meter() as m:
            complete(llm, tag)
        return m.cost.input_tokens

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(run, "A")
        f2 = pool.submit(run, "B")
        assert f1.result() == 100
        assert f2.result() == 250


def test_strip_back_matter_removes_references_and_appendix_but_keeps_limitations():
    paper = (
        "# Paper Title\n\n"
        "## 1 Introduction\n\n"
        + ("We study agent experience extraction in detail. " * 20)
        + "\n\n## Limitations\n\nOur method assumes English papers.\n\n"
        "## References\n\n[1] Doe et al., 2024.\n\n"
        "## A Additional Prompts\n\nLong appendix content.\n"
    )
    cleaned = documents.strip_back_matter(paper)
    assert "Limitations" in cleaned
    assert "Our method assumes English papers." in cleaned
    assert "References" not in cleaned
    assert "Long appendix content." not in cleaned

    # Skills keep their sections untouched even if a reference file heading matches.
    skill_doc = documents.Document(title="s", text=paper, kind="skill")
    assert any("Long appendix content" in s.observation for s in to_trajectory(skill_doc).steps)
    # Regular paper strips backmatter by default, and keeps it when strip_backmatter=False.
    paper_doc = read_text(paper)
    assert not any("Long appendix content" in s.observation for s in to_trajectory(paper_doc).steps)
    assert any(
        "Long appendix content" in s.observation
        for s in to_trajectory(paper_doc, strip_backmatter=False).steps
    )


def test_document_former_uses_identical_static_system_prompt_across_windows():
    text = "# Long\n\n" + "\n\n".join(
        f"## Section {i}\n\nParagraph {i}: " + ("actionable detail " * 80) for i in range(6)
    )
    llm = ScriptedLLM(lambda _p: json.dumps({"lessons": [], "procedures": []}))
    traj = to_trajectory(read_text(text, published="2025"))
    form(traj, [DocumentFormer(llm, window_chars=2000)], FormationContext())
    assert len(llm.calls) >= 2
    assert llm.calls[0].system is not None
    assert all(call.system == llm.calls[0].system for call in llm.calls)
    assert "<passages>" in llm.calls[0].prompt
    assert "JSON schema" in llm.calls[0].system


def test_deepseek_default_max_tokens_and_usage_details():
    from types import SimpleNamespace

    from agentexp.cost import meter
    from agentexp.llm.base import complete
    from agentexp.llm.deepseek import DeepSeekLLM

    class FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
                usage=SimpleNamespace(
                    prompt_tokens=1000,
                    completion_tokens=400,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=700),
                    completion_tokens_details=SimpleNamespace(reasoning_tokens=320),
                ),
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    llm = DeepSeekLLM(client=client)
    assert llm.max_tokens == 16384
    with meter() as metered:
        complete(llm, "hello", system="sys")
    assert metered.cost.input_tokens == 1000
    assert metered.cost.cached_input_tokens == 700
    assert metered.cost.output_tokens == 400
    assert metered.cost.reasoning_tokens == 320


def test_anchor_context_is_shared_across_windows_and_enforces_current_window_grounding():
    from agentexp.formation.document import build_anchor_context

    paper = (
        "# Paper Title\n\n"
        "## Abstract\n\nWe introduce FooMethod, an iterative refinement algorithm for agents.\n\n"
        "## 1 Introduction\n\n" + ("Intro motivation sentence. " * 60) + "\n\n"
        "## 2 Method\n\nFooMethod computes a calibration score before routing each query. "
        + ("Method detail sentence. " * 60)
        + "\n\n## 3 Experiments\n\n"
        + ("Experiment ablation result showing +5.2 gain on benchmark X. " * 60)
    )
    traj = to_trajectory(read_text(paper, published="2025"))
    anchor = build_anchor_context(traj)
    assert "Outline:" in anchor
    assert "Abstract" in anchor and "FooMethod" in anchor
    assert "[0]" in anchor

    # Multi-window run: later window cites both anchor [0] and current window span -> accepted;
    # citing ONLY anchor [0] from a later window -> rejected as not grounded in current window.
    wins = DocumentFormer(None, window_chars=2500).windows(traj)
    assert len(wins) >= 2
    calls = []

    def respond(prompt: str) -> str:
        calls.append(prompt)
        if len(calls) < len(wins):
            return json.dumps({"lessons": [], "procedures": []})
        last_idx = len(traj.steps) - 1
        return json.dumps(
            {
                "lessons": [
                    {
                        **LESSON,
                        "text": "Apply FooMethod calibration before routing.",
                        "evidence_spans": [[0, 0], [last_idx, last_idx]],
                        "quote": "Experiment ablation result showing +5.2 gain",
                    },
                    {
                        **LESSON,
                        "text": "Pure abstract restatement from a later window.",
                        "evidence_spans": [[0, 0]],
                        "quote": "We introduce FooMethod",
                    },
                ],
                "procedures": [],
            }
        )

    llm = ScriptedLLM(respond)
    res = form(traj, [DocumentFormer(llm, window_chars=2500)], FormationContext())
    assert len(llm.calls) >= 2
    assert "<document_context>" in llm.calls[0].prompt
    assert "<document_context>" in llm.calls[1].prompt
    # Same prefix before Passages across windows of the same paper (prefix-cacheable!)
    p0_prefix = llm.calls[0].prompt.split("Passages ")[0]
    p1_prefix = llm.calls[1].prompt.split("Passages ")[0]
    assert p0_prefix == p1_prefix
    assert len(res.units) == 1
    assert any("current window" in reason for _, reason in res.rejected)


def test_strip_boilerplate_keeps_related_work_and_limitations():
    paper = (
        "# Paper\n\n"
        "## 1 Introduction\n\n" + ("Intro body text. " * 30) + "\n\n"
        "## 2 Related Work\n\nPrior work studied X.\n\n"
        "## Limitations\n\nFails on non-English text.\n\n"
        "## Ethics Statement\n\nNo human subjects were involved.\n\n"
        "## Acknowledgments\n\nFunded by Grant 123.\n\n"
        "## References\n\n[1] Smith 2024.\n"
    )
    traj = to_trajectory(read_text(paper, published="2025"))
    joined = "\n".join(s.observation for s in traj.steps)
    assert "Prior work studied X." in joined
    assert "Fails on non-English text." in joined
    assert "No human subjects" not in joined
    assert "Funded by Grant 123" not in joined
    assert "Smith 2024" not in joined


def test_document_conditions_omit_key_from_schema_and_fill_none():
    trajectory = to_trajectory(read_text(ARTICLE, published="2025"))
    # Even if the model still includes a stray "key" field, document conditions always get key=None.
    stray = {
        **LESSON,
        "conditions": [
            {
                "kind": "environment",
                "statement": "requires an offline index",
                "essential": True,
                "key": "environment:offline_index",
                "excludes": False,
            },
            {
                "kind": "task",
                "statement": "fails on zero-overlap queries",
                "essential": True,
                "key": "fact:zero_overlap",
                "excludes": True,
            },
        ],
    }
    llm = reader([stray], [PROCEDURE])
    result = form(trajectory, [DocumentFormer(llm, language="en")], FormationContext())
    assert not result.rejected and len(result.units) == 2
    for unit in result.units:
        assert all(c.key is None for c in unit.conditions.items)
    system = llm.calls[0].system or ""
    schema_json = system.split("JSON schema:")[1]
    assert '"key":' not in schema_json
    assert "prerequisites" in system

    # Skills keep the keyed ConditionOut schema so tool/permission keys still pass through.
    skill_traj = to_trajectory(read_text(ARTICLE))
    skill_traj.environment["document"]["kind"] = "skill"
    skill_llm = reader([], [PROCEDURE])
    skill_res = form(skill_traj, [DocumentFormer(skill_llm, language="en")], FormationContext())
    assert len(skill_res.units) == 1
    assert skill_res.units[0].conditions.items[0].key == "permission:write_env"
    assert '"key":{"anyOf"' in (skill_llm.calls[0].system or "")


def test_pdf_line_joining_preserves_back_matter_heading_for_stripping():
    raw_pdf_text = (
        "1 Introduction\n"
        + ("We study calibrated search decisions across benchmarks.\n" * 40)
        + "7 Limitations\nOur method assumes access to output logits.\n"
        "References\nDoe et al. 2024. Some cited paper.\n"
        "Appendix A\nExtra hyperparameter tables.\n"
    )
    joined = documents._normalize(documents._join_pdf_lines(raw_pdf_text))
    cleaned = documents.strip_back_matter(joined)
    assert "Limitations" in cleaned and "output logits" in cleaned
    assert "Some cited paper" not in cleaned
    assert "Extra hyperparameter tables" not in cleaned
