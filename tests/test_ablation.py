"""The triage ablation (8.3), offline: synthetic PDFs, a fake OCR engine, a fake extractor that
reads the sub-PDF it is given, and a scripted model."""

import json
import re
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langsmith import Client, tracing_context
from pdf_builders import build_pdf
from test_eval_metrics import TID, make_case, make_plan
from test_extract import FakeExtractor
from test_llm import posted_runs
from test_triage import PROFIT_AND_LOSS, TURNOVER, FakeOcr, filler

from corpgraph.evals import ablation
from corpgraph.filings.inventory import inventory_pdf
from corpgraph.llm import LLMError
from corpgraph.models.filings import FilingItem
from corpgraph.models.qa import SelectedFiling
from corpgraph.qa.extract import PageStore, extract_pages
from corpgraph.qa.triage import OcrStrategy, triage_pdf


@pytest.fixture(autouse=True)
def no_tracing():
    with tracing_context(enabled=False):
        yield


# -- the OCR cache ---------------------------------------------------------------------------


def scanned(tmp_path, count=10, answer=7):
    pages = [PROFIT_AND_LOSS if n == answer else filler(n) for n in range(1, count + 1)]
    path = build_pdf(tmp_path / "scan.pdf", pages, scan=set(range(1, count + 1)))
    return path, {n: pages[n - 1] for n in range(1, count + 1)}


def test_a_saved_ocr_read_is_not_repeated_and_costs_what_it_did_the_first_time(tmp_path):
    path, texts = scanned(tmp_path)
    saved = ablation.Saved(tmp_path / "work")
    first_engine = FakeOcr(path, texts)
    first = triage_pdf(path, TURNOVER, engine=first_engine, ocr_cache=saved.ocr("doc-1"))
    assert first_engine.reads > 0

    # A new store object, so this also reads the cache back from disk.
    again = ablation.Saved(tmp_path / "work")
    second_engine = FakeOcr(path, texts)
    second = triage_pdf(path, TURNOVER, engine=second_engine, ocr_cache=again.ocr("doc-1"))

    assert second_engine.reads == 0
    assert (second.pages, second.ocr_pages) == (first.pages, first.ocr_pages)
    assert second.ocr_seconds == first.ocr_seconds > 0


def test_title_strips_are_saved_apart_from_whole_pages(tmp_path):
    path, texts = scanned(tmp_path, count=60, answer=40)
    saved = ablation.Saved(tmp_path / "work")
    engine = FakeOcr(path, texts)
    first = triage_pdf(
        path,
        TURNOVER,
        engine=engine,
        strategies=[OcrStrategy()],
        max_ocr_pages=10,
        ocr_cache=saved.ocr("doc-1"),
    )
    assert first.header_pages and 40 in first.pages

    engine = FakeOcr(path, texts)
    second = triage_pdf(
        path,
        TURNOVER,
        engine=engine,
        strategies=[OcrStrategy()],
        max_ocr_pages=10,
        ocr_cache=saved.ocr("doc-1"),
    )
    assert (engine.reads, engine.strip_reads) == (0, 0)
    assert (second.header_pages, second.pages) == (first.header_pages, first.pages)


def test_another_document_has_its_own_ocr_cache(tmp_path):
    saved = ablation.Saved(tmp_path)
    saved.ocr("doc-1").put("page", 1, "one", 2.0)
    assert saved.ocr("doc-1").get("page", 1) == ("one", 2.0)
    assert saved.ocr("doc-1").get("strip", 1) is None
    assert saved.ocr("doc-2").get("page", 1) is None


# -- the arms -----------------------------------------------------------------------------------


def test_each_triage_arm_runs_only_its_own_strategies():
    assert [s.name for s in ablation.arm_strategies("outline")] == ["outline"]
    assert [s.name for s in ablation.arm_strategies("text_layer")] == ["text_layer"]
    assert [s.name for s in ablation.arm_strategies("fast_ocr")] == ["fast_ocr"]
    assert ablation.arm_strategies("chain") is None


def test_the_full_arm_ranks_the_statement_first_and_skips_the_contents_page():
    texts = {
        1: "Cover",
        2: "Contents\nStrategic report 3\nProfit and loss account 4\nBalance sheet 5\n"
        "Notes to the financial statements 6\nturnover turnover profit and loss account",
        3: "Our turnover grew. Turnover is a key measure. Cost of sales and gross profit rose.",
        # Docling's image placeholders must not use up the lines a heading is looked for in.
        4: "<!-- image -->\n\n<!-- image -->\n\n<!-- image -->\n\n<!-- image -->\n\n"
        "## Profit and loss account\n\nTurnover 100\nCost of sales 60\nGross profit 40",
        5: "Nothing here",
    }
    ranked = ablation.rank_full_text(texts, TURNOVER, page_count=5)
    assert ranked[0] == 4
    assert 2 not in ranked and 5 not in ranked


# -- a whole run, offline ----------------------------------------------------------------------


class AnswerModel:
    """Quotes the turnover line of whichever source has it, otherwise says it is not there."""

    def __init__(self, down: bool = False) -> None:
        self.calls = 0
        self.down = down

    async def structured(self, alias, messages, schema, **options):
        self.calls += 1
        if self.down:
            raise LLMError("every model is busy")
        prompt = messages[-1]["content"]
        data = {"status": "not_found", "answer": "Not on these pages.", "evidence": []}
        if "Turnover 1,000,000" in prompt:
            # The id of the last "[S<n>]" header before the line is the source that holds it.
            before = prompt[: prompt.index("Turnover 1,000,000")]
            source = re.findall(r"\[(S\d+)\]", before)[-1]
            data = {
                "status": "answered",
                "answer": "Turnover was 1,000,000.",
                "evidence": [{"source": source, "quote": "Turnover 1,000,000"}],
            }
        return SimpleNamespace(
            data=schema.model_validate(data),
            call=SimpleNamespace(
                model="fake/model",
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
                cost_usd=None,
                seconds=0.1,
            ),
        )


def make_question(tmp_path, count=12, answer=5, split="dev"):
    pages = [PROFIT_AND_LOSS if n == answer else filler(n) for n in range(1, count + 1)]
    path = build_pdf(tmp_path / "digital.pdf", pages)
    case = make_case(
        expected_values=["1,000,000"],
        evidence=[
            {
                "kind": "filing_page",
                "transaction_id": TID,
                "made_up_date": "2012-12-31",
                "page": answer,
                "quote": "Turnover 1,000,000",
            }
        ],
        split=split,
    )
    (question,) = ablation.ablation_questions([case])
    question.plan = make_plan()
    question.document = ablation.Document(
        path=path,
        document_id="doc-1",
        page_count=inventory_pdf(path).page_count,
        selected=SelectedFiling(
            rank=1,
            filing=FilingItem(transaction_id=TID, type="AA", date=date(2013, 3, 1).isoformat()),
            as_at=date(2012, 12, 31),
            reason="the labelled filing",
        ),
    )
    return question


async def run_all(tmp_path, question, model, extractor):
    saved = ablation.Saved(tmp_path / "work")
    ablation.run_triage([question], saved, engine=object())  # digital pages: OCR is never used
    ablation.run_docling([question], saved, extractor)
    finished = await ablation.run_answers([question], saved, model, extractor.name)
    report = ablation.build_report([question], [], saved, extractor.name, {})
    return finished, report


async def test_a_whole_run_scores_every_arm_and_holds_no_page_text(tmp_path):
    question = make_question(tmp_path)
    model, extractor = AnswerModel(), FakeExtractor()
    finished, report = await run_all(tmp_path, question, model, extractor)

    assert finished
    rows = {r["arm"]: r for r in report["rows"]}
    assert set(rows) == set(ablation.ARMS)
    # The digital document has no contents page and no image pages: two arms find nothing.
    for arm in ("outline", "fast_ocr"):
        assert rows[arm]["pages"] == [] and not rows[arm]["hit"], arm
        assert (rows[arm]["status"], rows[arm]["correct"]) == ("not_found", False)
        assert rows[arm]["docling_seconds"] == 0.0
    for arm in ("full", "text_layer", "chain", "labelled"):
        assert rows[arm]["pages"] == [4, 5, 6] and rows[arm]["hit"], arm
        assert (rows[arm]["correct"], rows[arm]["citation"]) == (True, True), arm
    assert rows["full"]["pages_processed"] == 12
    assert rows["chain"]["pages_processed"] == 3
    assert rows["labelled"]["seconds"] is None
    assert rows["full"]["seconds"] == pytest.approx(rows["full"]["docling_seconds"], abs=0.01)

    # Four arms chose the same pages, so the same evidence was asked about once.
    assert model.calls == 1
    assert report["summary"]["dev"]["chain"]["correct"] == 1
    # Three strategies tie on recall and correctness. Which is fastest is timing noise on files
    # this small (the rule itself is tested below).
    assert report["decision"]["default"] in ("full", "text_layer", "chain")
    assert "Cost of sales" not in json.dumps(report)
    assert report["documents"][TID]["pages"] == 12


async def test_a_second_run_does_no_work_again(tmp_path):
    question = make_question(tmp_path)
    await run_all(tmp_path, question, AnswerModel(), FakeExtractor())
    model, extractor = AnswerModel(), FakeExtractor()
    _, report = await run_all(tmp_path, question, model, extractor)
    assert (model.calls, extractor.calls) == (0, [])
    assert len(report["rows"]) == len(ablation.ARMS)


async def test_docling_is_run_once_for_the_filing_and_once_per_distinct_page_set(tmp_path):
    question = make_question(tmp_path)
    extractor = FakeExtractor()
    await run_all(tmp_path, question, AnswerModel(), extractor)
    # The whole filing, then pages 4-6, which text_layer and chain both chose.
    assert [len(call) for call in extractor.calls] == [12, 3]


async def test_with_no_model_the_pages_are_still_reported_and_no_default_is_chosen(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(ablation, "MODEL_WAIT", 0)
    monkeypatch.setattr(ablation, "GIVE_UP_AFTER", 1)
    question = make_question(tmp_path)
    finished, report = await run_all(tmp_path, question, AnswerModel(down=True), FakeExtractor())

    assert not finished
    rows = {r["arm"]: r for r in report["rows"]}
    assert rows["chain"]["hit"] and rows["chain"]["correct"] is None
    assert report["decision"]["default"] is None

    finished, report = await run_all(tmp_path, question, AnswerModel(), FakeExtractor())
    assert finished and report["decision"]["default"] is not None


def test_only_answered_questions_with_a_labelled_page_are_used():
    register = make_case(
        id="b",
        type="current_ownership",
        question="Who owns it now?",
        expected_method="register",
        evidence=[{"kind": "register", "source": "pscs", "register_snapshot": "2026-11-23"}],
        verification={"method": "register", "by": "x", "on": "2026-11-23"},
    )
    cases = [make_case(id="a"), register, make_case(id="c", split="dev")]
    assert [q.case.id for q in ablation.ablation_questions(cases)] == ["a", "c"]
    assert [q.case.id for q in ablation.ablation_questions(cases, "dev")] == ["c"]
    assert [q.case.id for q in ablation.ablation_questions(cases, only=["a"])] == ["a"]


def test_plans_are_reused_from_a_saved_eval_report():
    report = {
        "cases": [
            {"id": "a", "observed": {"answer": {"plan": {"intent": "officers"}}}},
            {"id": "b", "observed": {"answer": None}},
        ]
    }
    assert ablation.seed_plans(report) == {"a": {"intent": "officers"}}


# -- the rule for the default ---------------------------------------------------------------------


def arm(hits, correct, seconds, answered=19):
    return {"hits": hits, "correct": correct, "median_seconds": seconds, "answered_n": answered}


def dev(**arms):
    base = {name: arm(0, 0, 1.0) for name in ablation.STRATEGY_ARMS}
    base.update(arms)
    return base


def test_the_fastest_of_the_arms_tied_on_recall_and_correctness_wins():
    summary = dev(full=arm(19, 18, 300.0), chain=arm(18, 17, 60.0), fast_ocr=arm(18, 17, 90.0))
    assert ablation.choose_default(summary, 19)["default"] == "chain"


def test_recall_comes_before_speed():
    summary = dev(full=arm(19, 18, 300.0), chain=arm(17, 18, 1.0))
    assert ablation.choose_default(summary, 19)["default"] == "full"


def test_correct_answers_come_before_speed_among_arms_tied_on_recall():
    summary = dev(full=arm(19, 18, 300.0), chain=arm(19, 16, 1.0))
    assert ablation.choose_default(summary, 19)["default"] == "full"


def test_the_ceiling_is_never_chosen():
    summary = dev(chain=arm(18, 17, 60.0))
    summary["labelled"] = arm(19, 19, 0.0)
    assert ablation.choose_default(summary, 19)["default"] == "chain"


def test_no_default_while_an_arm_is_incomplete():
    summary = dev(chain=arm(18, 17, 60.0, answered=18))
    decision = ablation.choose_default(summary, 19)
    assert decision["default"] is None and "chain" in decision["why"]


def test_a_wrong_answer_shown_as_answered_is_counted_apart_from_not_found():
    row = {
        "hit": False,
        "ranked_first": False,
        "seconds": 1.0,
        "triage_seconds": 1.0,
        "docling_seconds": 0.0,
        "ocr_pages": 1,
        "header_strips": 0,
        "pages_processed": 3,
        "citation": False,
    }
    summary = ablation.summarise_arm(
        [
            {**row, "status": "answered", "correct": False},
            {**row, "status": "not_found", "correct": False},
            {**row, "status": "answered", "correct": True, "citation": True},
            {**row, "status": None, "correct": None},
        ]
    )
    assert (summary["answered_n"], summary["correct"], summary["wrong_shown"]) == (3, 1, 1)
    assert summary["passed"] == 1


# -- what triage and extraction put in a trace -----------------------------------------------------


def test_triage_and_extraction_are_traced_without_page_text(tmp_path):
    path = build_pdf(tmp_path / "d.pdf", [filler(1), PROFIT_AND_LOSS, filler(3)])
    client = MagicMock(spec=Client)
    with tracing_context(enabled=True, client=client):
        outcome = triage_pdf(path, TURNOVER, use_ocr=False)
        extract_pages(
            path, "doc-1", outcome.pages, extractor=FakeExtractor(), store=PageStore(":memory:")
        )

    runs = {r["name"]: r for r in posted_runs(client)}
    assert set(runs) == {"triage-pdf", "extract-pages"}
    assert runs["triage-pdf"]["inputs"] == {
        "pdf": "d.pdf",
        "target": "financial figure: turnover",
        "use_ocr": False,
        "strategies": "chain",
    }
    assert runs["triage-pdf"]["outputs"]["pages"] == [1, 2, 3]
    assert [r["strategy"] for r in runs["triage-pdf"]["outputs"]["runs"]]
    assert runs["extract-pages"]["inputs"] == {"document_id": "doc-1", "pages": [1, 2, 3]}
    assert runs["extract-pages"]["outputs"]["converted_pages"] == [1, 2, 3]
    assert "Cost of sales" not in str(runs)
