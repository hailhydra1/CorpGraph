"""The pipeline (7.1): plan -> route -> select -> figures or pages -> answer.

Filing selection runs for real on the recorded history of Dyson UK Group (07086916); the language
model is a scripted fake provider; triage, download and extraction are fakes that record what they
were asked, so the tests can say which filings were opened and which pages were read.
"""

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from langsmith import tracing_context
from test_answer import GEMINI, GROQ_120, model_reply
from test_answer import plan as make_plan
from test_planner import FakeProvider, plan_json, reply
from test_psc import make_client
from test_select import DYSON, HistoryCH

from corpgraph.config import Settings
from corpgraph.llm import LLM
from corpgraph.models.extract import ExtractedPage, ExtractionResult
from corpgraph.models.ixbrl import FigureResult, FigureValue, FilingFigures
from corpgraph.models.qa import RouteResult
from corpgraph.models.triage import PageCandidate, TriageOutcome
from corpgraph.qa import pipeline
from corpgraph.qa.pipeline import PipelineTools, answer_question
from corpgraph.qa.select import select_filings

GROQ_20 = "groq/openai/gpt-oss-20b"
TODAY = date(2026, 11, 13)
QUESTION = "What was Dyson's turnover in 2012?"


@pytest.fixture(autouse=True)
def _tracing_off():
    with tracing_context(enabled=False):
        yield


def make_llm(script: dict[str, list]) -> tuple[LLM, FakeProvider]:
    provider = FakeProvider(script)
    settings = Settings(
        _env_file=None,
        groq_api_key="k1",
        gemini_api_key="k2",
        llm_models={"fast": [GROQ_20, GEMINI], "smart": [GROQ_120, GEMINI]},
        llm_retries=0,
    )
    return LLM(settings, completion=provider), provider


def turnover_plan(year: int = 2012) -> dict:
    return plan_json(
        intent="financial_figure",
        metric="turnover",
        ownership_focus=None,
        period={"kind": "year", "year": year, "end_year": None, "as_of": None},
    )


PAGE_TEXT = "Consolidated income statement\n| Turnover | 2 | 1,234,567 | 1,100,000 |"


class FakeTools:
    """Download, triage and extraction doubles that log what was opened and read."""

    def __init__(
        self, *, texts: dict[str, str] | None = None, found: dict[str, bool] | None = None
    ):
        self.texts = texts or {}
        self.found = found or {}
        self.downloaded: list[str] = []
        self.triaged: list[Path] = []
        self.extracted: list[tuple[str, list[int]]] = []

    def tools(self) -> PipelineTools:
        async def fetch_pdf(company_number: str, tid: str):
            self.downloaded.append(tid)
            if self.texts.get(tid) == "download fails":
                raise RuntimeError("download failed")
            return Path(f"{tid}.pdf"), f"doc-{tid}"

        def triage(path: Path, target, cancel=None) -> TriageOutcome:
            self.triaged.append(path)
            tid = path.stem
            if not self.found.get(tid, True):
                return TriageOutcome()
            return TriageOutcome(
                chosen_by="outline",
                candidates=[PageCandidate(page=12, score=9, reason="heading")],
                pages=[11, 12, 13],
            )

        def extract(path: Path, document_id: str, pages: list[int], progress, cancel=None):
            self.extracted.append((path.stem, pages))
            progress("convert", "Reading pages 11-13", 0, 3)
            text = self.texts.get(path.stem, PAGE_TEXT)
            return ExtractionResult(
                document_id=document_id,
                pages=[ExtractedPage(page=12, markdown=text)],
                requested=pages,
                converted_pages=[12],
            )

        return PipelineTools(fetch_pdf=fetch_pdf, triage=triage, extract=extract)


@pytest.fixture
def route_to_filings(monkeypatch):
    """The router is tested in test_router.py; here a financial question reaches the filings."""

    async def route(client, number, plan, *, question=None, today=None):
        return RouteResult(route="filings", reason="Figures come from the accounts.")

    monkeypatch.setattr(pipeline, "route_question", route)


async def ask(
    script: dict[str, list],
    *,
    tools: FakeTools | None = None,
    ch: HistoryCH | None = None,
    question: str = QUESTION,
    **kwargs,
):
    llm, provider = make_llm(script)
    events: list = []
    ch = ch or HistoryCH()
    async with make_client(ch) as client:
        answer = await answer_question(
            client,
            DYSON,
            question,
            tools=(tools or FakeTools()).tools(),
            llm=llm,
            on_event=events.append,
            today=TODAY,
            **kwargs,
        )
    return answer, events, provider, ch


# The filings selection picks for turnover in 2012, best first (see test_select): accounts to
# 2012-12-31, then 2013-12-31 (its comparative column), then 2011-12-31.


async def selected_ids(count: int = 3) -> list[str]:
    async with make_client(HistoryCH()) as client:
        selection = await select_filings(
            client,
            DYSON,
            make_plan("financial_figure", "year", year=2012, metric="turnover"),
            today=TODAY,
        )
    return [s.filing.transaction_id for s in selection.selected][:count]


# --- questions that end before any filing is opened ----------------------------------------------


async def test_a_question_nothing_can_answer_is_not_answered_and_touches_nothing():
    llm_plan = plan_json(
        answerable_in_principle=False, unanswerable_reason="UK accounts are annual, not quarterly."
    )
    tools = FakeTools()
    answer, events, provider, ch = await ask({GROQ_20: [reply(llm_plan)]}, tools=tools)
    assert answer.status == "not_answerable"
    assert answer.text == "UK accounts are annual, not quarterly."
    assert ch.requests == []
    assert tools.downloaded == []
    assert [c["model"] for c in provider.calls] == [GROQ_20]
    assert events[-1].step == "done"


async def test_a_refused_question_is_reported_as_refused(monkeypatch):
    async def route(client, number, plan, *, question=None, today=None):
        return RouteResult(route="refused", reason="I do not answer questions about a person.")

    monkeypatch.setattr(pipeline, "route_question", route)
    answer, _, _, ch = await ask({GROQ_20: [reply(plan_json())]})
    assert (answer.status, answer.text) == ("refused", "I do not answer questions about a person.")
    assert ch.document_requests() == []


async def test_a_register_answer_needs_no_filing_and_no_second_model_call(monkeypatch):
    async def route(client, number, plan, *, question=None, today=None):
        return RouteResult(
            route="officers", answer="Eleven people held office.", facts=["a", "b"], caveats=["c"]
        )

    monkeypatch.setattr(pipeline, "route_question", route)
    tools = FakeTools()
    answer, events, provider, ch = await ask({GROQ_20: [reply(plan_json())]}, tools=tools)
    assert answer.status == "answered"
    assert answer.method == "register"
    assert (answer.text, answer.facts, answer.caveats) == (
        "Eleven people held office.",
        ["a", "b"],
        ["c"],
    )
    assert answer.citations[0].kind == "register"
    assert ch.history_categories() == [] and ch.document_requests() == []
    assert tools.downloaded == []
    assert len(provider.calls) == 1  # the plan; nothing else
    assert [e.step for e in events] == ["plan", "plan", "route", "route", "done"]


# --- the iXBRL path -------------------------------------------------------------------------------


def tagged(tid: str, as_at: str, *values: FigureValue, status="found", error=None) -> FilingFigures:
    matched = [v for v in values if v.period_end.year == 2012]
    return FilingFigures(
        transaction_id=tid,
        as_at=date.fromisoformat(as_at),
        result=None
        if error
        else FigureResult(metric="turnover", status=status, values=list(values), reason="reason"),
        matched=matched,
        error=error,
    )


def turnover(end: str, amount: int, role="current") -> FigureValue:
    return FigureValue(
        concept="TurnoverRevenue",
        value=Decimal(amount),
        unit="GBP",
        period_start=date(int(end[:4]), 1, 1),
        period_end=date.fromisoformat(end),
        role=role,
    )


def tags_say(monkeypatch, *by_position: FilingFigures):
    """read_figures returns these, ignoring the real tags (parsed in test_figures.py)."""

    async def read_figures(client, store, number, plan, selection):
        return list(by_position)

    monkeypatch.setattr(pipeline, "read_figures", read_figures)


async def test_a_tagged_figure_answers_without_triage_extraction_or_a_second_model_call(
    route_to_filings, monkeypatch
):
    first, *_ = await selected_ids()
    tags_say(monkeypatch, tagged(first, "2012-12-31", turnover("2012-12-31", 1234567)))
    tools = FakeTools()
    answer, events, provider, _ = await ask({GROQ_20: [reply(turnover_plan())]}, tools=tools)
    assert answer.status == "answered"
    assert answer.method == "ixbrl"
    assert "£1,234,567" in answer.text
    assert answer.citations[0].transaction_id == first
    assert tools.downloaded == [] and tools.triaged == [] and tools.extracted == []
    assert len(provider.calls) == 1
    assert [f.method for f in answer.filings_read] == ["ixbrl"]
    assert "extract" not in answer.timings


async def test_a_filing_that_says_the_figure_is_absent_is_the_answer_and_is_not_opened_as_pdf(
    route_to_filings, monkeypatch
):
    first, *_ = await selected_ids()
    tags_say(monkeypatch, tagged(first, "2012-12-31", status="not_in_filing"))
    tools = FakeTools()
    answer, _, _, _ = await ask({GROQ_20: [reply(turnover_plan())]}, tools=tools)
    assert answer.status == "not_in_filing"
    assert answer.text == "reason"
    assert tools.downloaded == []


async def test_untagged_figures_fall_through_to_the_pdf(route_to_filings, monkeypatch):
    first, *_ = await selected_ids()
    tags_say(monkeypatch, tagged(first, "2012-12-31", status="not_tagged"))
    tools = FakeTools()
    answer, _, _, _ = await ask(
        {GROQ_20: [reply(turnover_plan())], GROQ_120: [model_reply()]},
        tools=tools,
    )
    assert answer.status == "answered"
    assert answer.method == "pdf"
    assert tools.downloaded == [first]


async def test_a_filing_the_tags_already_settled_is_not_read_again_as_pdf(
    route_to_filings, monkeypatch
):
    first, second, third = await selected_ids()
    tags_say(
        monkeypatch,
        tagged(first, "2012-12-31", status="not_tagged"),
        # Has tags, but none for 2012: its PDF will not have a 2012 column to read either.
        tagged(second, "2013-12-31", turnover("2013-12-31", 5)),
        tagged(third, "2011-12-31", error="unreadable"),
    )
    tools = FakeTools()
    nothing = model_reply(status="not_found", answer="No turnover.")
    await ask(
        {GROQ_20: [reply(turnover_plan())], GROQ_120: [nothing, nothing]},
        tools=tools,
        max_filings=5,
    )
    assert tools.downloaded == [first, third]


# --- the PDF path ---------------------------------------------------------------------------------


async def test_the_pdf_path_reads_the_best_filing_and_cites_its_page(route_to_filings):
    first, *_ = await selected_ids()
    tools = FakeTools()
    answer, events, provider, _ = await ask(
        {
            GROQ_20: [reply(turnover_plan())],
            GROQ_120: [model_reply(evidence=[{"source": "S1", "quote": "Turnover 2 1,234,567"}])],
        },
        tools=tools,
    )
    assert answer.status == "answered"
    assert answer.method == "pdf"
    [citation] = answer.citations
    assert (citation.transaction_id, citation.document_id, citation.page) == (
        first,
        f"doc-{first}",
        12,
    )
    assert citation.verified
    # One filing was enough: the others were never downloaded.
    assert tools.downloaded == [first]
    assert tools.extracted == [(first, [11, 12, 13])]
    assert [(f.transaction_id, f.method, f.pages) for f in answer.filings_read] == [
        (first, "pdf", [12])
    ]
    # Accounting for cost and latency (8.2): every model call and every step.
    assert [c.step for c in answer.llm_calls] == ["plan", "answer"]
    assert set(answer.timings) >= {"plan", "route", "select", "triage", "extract", "answer"}
    # Progress, in the order 7.2 will show it.
    steps = [e.step for e in events]
    assert steps.index("plan") < steps.index("route") < steps.index("select")
    assert steps.index("select") < steps.index("triage") < steps.index("extract")
    assert steps.index("extract") < steps.index("answer") < steps.index("done")
    assert next(e for e in events if e.step == "triage" and e.data.get("pages")).data["pages"] == [
        11,
        12,
        13,
    ]
    assert any(e.step == "extract" and e.data.get("stage") == "convert" for e in events)


async def test_the_prompt_the_model_gets_has_the_page_text_and_the_period(route_to_filings):
    tools = FakeTools()
    _, _, provider, _ = await ask(
        {GROQ_20: [reply(turnover_plan())], GROQ_120: [model_reply()]}, tools=tools
    )
    answer_call = provider.calls[1]
    assert answer_call["model"] == GROQ_120
    user = answer_call["messages"][1]["content"]
    assert "1,234,567" in user
    assert "the financial year ending in 2012" in user
    assert "page 12" in user


async def test_a_filing_without_the_answer_is_followed_by_the_next_best_one(route_to_filings):
    first, second, _ = await selected_ids()
    tools = FakeTools()
    answer, _, provider, _ = await ask(
        {
            GROQ_20: [reply(turnover_plan())],
            GROQ_120: [
                model_reply(status="not_found", answer="Only the strategic report."),
                model_reply(),
            ],
        },
        tools=tools,
    )
    assert answer.status == "answered"
    assert tools.downloaded == [first, second]
    assert answer.citations[0].transaction_id == second
    assert [(f.transaction_id, f.note is None) for f in answer.filings_read] == [
        (first, False),
        (second, True),
    ]


async def test_it_gives_up_after_max_filings_and_says_what_was_read(route_to_filings):
    first, second, _ = await selected_ids()
    nothing = model_reply(status="not_found", answer="No turnover on these pages.")
    answer, _, provider, _ = await ask(
        {GROQ_20: [reply(turnover_plan())], GROQ_120: [nothing, nothing]},
        tools=FakeTools(),
        max_filings=2,
    )
    assert answer.status == "not_found"
    assert not answer.ok
    assert "I read 2 filings" in answer.text
    assert first in answer.text and second in answer.text
    assert "does not mean it is not in other filings" in answer.text
    assert answer.caveats[0] == "Figures come from the accounts."
    assert len(provider.calls) == 3  # plan + two answers, not a third filing


async def test_max_filings_one_reads_only_the_best_filing(route_to_filings):
    first, *_ = await selected_ids()
    tools = FakeTools()
    answer, *_ = await ask(
        {
            GROQ_20: [reply(turnover_plan())],
            GROQ_120: [model_reply(status="not_found", answer="No.")],
        },
        tools=tools,
        max_filings=1,
    )
    assert answer.status == "not_found"
    assert tools.downloaded == [first]
    assert "I read 1 filing " in answer.text


async def test_a_filing_that_cannot_be_downloaded_or_triaged_is_skipped_not_fatal(route_to_filings):
    first, second, _ = await selected_ids()
    tools = FakeTools(texts={first: "download fails"})
    answer, *_ = await ask(
        {GROQ_20: [reply(turnover_plan())], GROQ_120: [model_reply()]}, tools=tools
    )
    assert answer.status == "answered"
    assert answer.citations[0].transaction_id == second
    assert "could not be fetched" in answer.filings_read[0].note

    first, second, _ = await selected_ids()
    tools = FakeTools(found={first: False})
    answer, *_ = await ask(
        {GROQ_20: [reply(turnover_plan())], GROQ_120: [model_reply()]}, tools=tools
    )
    assert answer.status == "answered"
    assert tools.extracted[0][0] == second
    assert answer.filings_read[0].note == "No page looked likely to hold the answer."


async def test_an_unverified_answer_is_kept_only_if_no_later_filing_does_better(route_to_filings):
    invented = model_reply(evidence=[{"source": "S1", "quote": "Turnover 2 9,999,999"}])
    answer, *_ = await ask(
        {GROQ_20: [reply(turnover_plan())], GROQ_120: [invented, model_reply()]},
        tools=FakeTools(),
    )
    assert answer.status == "answered"
    assert answer.citations[0].verified

    answer, *_ = await ask(
        {GROQ_20: [reply(turnover_plan())], GROQ_120: [invented, invented]},
        tools=FakeTools(),
    )
    assert answer.status == "unverified"
    assert not answer.ok


async def test_pages_with_no_readable_text_count_as_a_filing_that_did_not_have_it(route_to_filings):
    first, second, _ = await selected_ids()
    tools = FakeTools(texts={first: "<!-- image -->"})
    answer, *_ = await ask(
        {GROQ_20: [reply(turnover_plan())], GROQ_120: [model_reply()]}, tools=tools
    )
    assert answer.status == "answered"
    assert answer.filings_read[0].note == "The pages chosen had no readable text."
    assert answer.citations[0].transaction_id == second


async def test_a_company_with_no_matching_filing_says_so_without_reading_anything(route_to_filings):
    tools = FakeTools()
    answer, *_ = await ask(
        {GROQ_20: [reply(turnover_plan(1990))]},
        tools=tools,
    )
    assert answer.status == "not_found"
    assert "No filing of this company looks like it covers that question." in answer.text
    assert tools.downloaded == []


async def test_filings_the_document_api_says_have_no_pdf_are_not_opened(
    route_to_filings, monkeypatch
):
    real = pipeline.select_filings

    async def select_without_pdfs(*args, **kwargs):
        selection = await real(*args, **kwargs)
        for s in selection.selected:
            s.has_pdf = False
        return selection

    monkeypatch.setattr(pipeline, "select_filings", select_without_pdfs)
    tools = FakeTools()
    answer, *_ = await ask({GROQ_20: [reply(turnover_plan())]}, tools=tools)
    assert answer.status == "not_found"
    assert answer.text == "The filings that might cover that have no readable document."
    assert tools.downloaded == []


async def test_a_filing_whose_document_lookup_failed_is_still_tried(route_to_filings):
    # has_pdf is None (unknown), not False: the download decides.
    first, *_ = await selected_ids()
    tools = FakeTools()
    answer, *_ = await ask(
        {GROQ_20: [reply(turnover_plan())], GROQ_120: [model_reply()]},
        tools=tools,
        ch=HistoryCH(no_documents=True),
    )
    assert answer.status == "answered"
    assert tools.downloaded == [first]


# -- cancelling ---------------------------------------------------------------------------------


async def test_cancelling_a_question_tells_the_worker_threads_to_stop(route_to_filings):
    """Cancelling the task only stops waiting for the thread; the event is what stops the OCR."""
    import asyncio
    import threading

    started = threading.Event()
    stopped = threading.Event()
    seen: list[threading.Event] = []

    def slow_triage(path, target, cancel):
        seen.append(cancel)
        started.set()
        # Stands in for OCR page after page: runs until it is told to stop.
        # Bounded, so a missing cancel fails the test instead of hanging it.
        for _ in range(500):
            if cancel.is_set():
                stopped.set()
                break
            cancel.wait(0.01)
        raise RuntimeError("stopped")

    fake = FakeTools()
    tools = fake.tools()
    tools.triage = slow_triage
    llm, _ = make_llm({GROQ_20: [reply(turnover_plan())]})

    async with make_client(HistoryCH()) as client:
        task = asyncio.ensure_future(
            answer_question(client, DYSON, QUESTION, tools=tools, llm=llm, today=TODAY)
        )
        assert await asyncio.to_thread(started.wait, 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert await asyncio.to_thread(stopped.wait, 5), "the worker thread was never told to stop"
    assert seen[0].is_set()
