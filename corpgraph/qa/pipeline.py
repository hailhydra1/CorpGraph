"""The whole question-answering pipeline for one company (7.1).

    plan -> route -> select filings -> (iXBRL figures | triage -> extract) -> answer

Each step is a module of its own (planner, router, select, figures, triage, extract, answer); this
one only decides what to do next and reports progress. The order is cheapest evidence first:

1. a question the registers can answer never touches a filing (router);
2. a financial figure that an iXBRL filing tags is read from the tags, with no OCR (figures);
3. otherwise the selected filings are read one at a time, best first: page triage picks the pages,
   Docling reads them, a model answers from them. It stops at the first filing whose answer checks
   out, because reading a scanned filing costs minutes, and gives up after `max_filings`.

Triage and extraction are blocking and CPU-bound, so they run on a worker thread; they sit behind
`PipelineTools` so tests (and the 8.x evals) can substitute them.

`on_event` receives a `PipelineEvent` as each step starts or finishes, always on the event loop
thread, so a caller can push it to a browser (7.2) without locking.
"""

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from corpgraph.ch import CompaniesHouseClient
from corpgraph.config import Settings, get_settings
from corpgraph.filings import DocumentStore, fetch_filing_document
from corpgraph.llm import LLM, get_llm
from corpgraph.models.answer import Answer, FilingRead, LLMCall, PipelineEvent, PipelineStep
from corpgraph.models.extract import ExtractionResult
from corpgraph.models.ixbrl import FilingFigures
from corpgraph.models.qa import FilingSelection, QuestionPlan, SelectedFiling
from corpgraph.models.triage import TriageOutcome
from corpgraph.qa.answer import (
    answer_from_figures,
    answer_from_pages,
    answer_from_route,
    build_sources,
    filing_label,
    not_in_filing_answer,
)
from corpgraph.qa.figures import read_figures
from corpgraph.qa.planner import plan_question
from corpgraph.qa.router import route_question
from corpgraph.qa.select import llm_tiebreaker, select_filings
from corpgraph.qa.targets import TriageTarget, target_for

DEFAULT_MAX_FILINGS = 2

EventFn = Callable[[PipelineEvent], None]
# (stage, message, done, total): what extract_pages reports.
ProgressFn = Callable[[str, str, int | None, int | None], None]


@dataclass
class PipelineTools:
    """The three heavy steps, replaceable. Each returns what the real one does."""

    # (company number, transaction id) -> (local PDF path, Document API id)
    fetch_pdf: Callable[[str, str], Awaitable[tuple[Path, str]]]
    # (pdf path, target, cancel) -> pages. Both run on a worker thread and stop early, raising
    # `Cancelled`, when `cancel` is set (see qa/cancel.py).
    triage: Callable[[Path, TriageTarget, threading.Event], TriageOutcome]
    # (pdf path, document id, pages, progress, cancel) -> the pages' content
    extract: Callable[[Path, str, list[int], ProgressFn, threading.Event], ExtractionResult]


def default_tools(
    client: CompaniesHouseClient,
    store: DocumentStore,
    settings: Settings | None = None,
    *,
    use_ocr: bool = True,
) -> PipelineTools:
    """Real triage (RapidOCR), real extraction (Docling, with the on-disk page cache)."""
    from corpgraph.qa.extract import DoclingExtractor, PageStore, extract_pages
    from corpgraph.qa.triage import triage_pdf

    settings = settings or get_settings()
    extractor = DoclingExtractor()
    pages = PageStore(Path(settings.cache_dir) / "pages.sqlite")

    async def fetch_pdf(company_number: str, transaction_id: str) -> tuple[Path, str]:
        found = await fetch_filing_document(client, company_number, transaction_id)
        return await store.get(client, found.document, "pdf"), found.document.document_id

    def extract(
        path: Path,
        document_id: str,
        wanted: list[int],
        progress: ProgressFn,
        cancel: threading.Event,
    ):
        return extract_pages(
            path,
            document_id,
            wanted,
            extractor=extractor,
            store=pages,
            progress=progress,
            cancel=cancel,
        )

    return PipelineTools(
        fetch_pdf=fetch_pdf,
        triage=lambda path, target, cancel: triage_pdf(
            path, target, use_ocr=use_ocr, cancel=cancel
        ),
        extract=extract,
    )


class _Run:
    """State of one question: the answer being built, the clock, and the event hook."""

    def __init__(self, on_event: EventFn | None) -> None:
        self.on_event = on_event
        # Set when the question is cancelled, so its worker threads stop (qa/cancel.py).
        self.cancel = threading.Event()
        self.timings: dict[str, float] = {}
        self.calls: list[LLMCall] = []
        self.filings_read: list[FilingRead] = []

    def emit(self, step: PipelineStep, message: str, **data: object) -> None:
        if self.on_event:
            self.on_event(PipelineEvent(step=step, message=message, data=data))

    def add_time(self, step: str, started: float) -> None:
        self.timings[step] = round(self.timings.get(step, 0.0) + time.perf_counter() - started, 3)

    def finish(self, answer: Answer) -> Answer:
        answer.timings = self.timings
        answer.llm_calls = self.calls
        answer.filings_read = self.filings_read
        self.emit("done", answer.text, status=answer.status)
        return answer


async def answer_question(
    client: CompaniesHouseClient,
    company_number: str,
    question: str,
    *,
    store: DocumentStore | None = None,
    tools: PipelineTools | None = None,
    llm: LLM | None = None,
    on_event: EventFn | None = None,
    max_filings: int = DEFAULT_MAX_FILINGS,
    today: date | None = None,
    use_ocr: bool = True,
) -> Answer:
    """Answer `question` about the company, or say why it cannot be.

    Raises ValueError for an empty or over-long question or a malformed company number,
    NotFoundError for an unknown company, `LLMError` when no model can plan or answer, and
    `CompaniesHouseError` when Companies House fails; those are not answers, so they are not
    turned into one. If the task is cancelled (the client went away), the worker threads doing
    OCR and extraction are told to stop too.
    """
    run = _Run(on_event)
    try:
        return await _answer(
            run, client, company_number, question, store, tools, llm, max_filings, today, use_ocr
        )
    except asyncio.CancelledError:
        run.cancel.set()
        raise


async def _answer(
    run: _Run,
    client: CompaniesHouseClient,
    company_number: str,
    question: str,
    store: DocumentStore | None,
    tools: PipelineTools | None,
    llm: LLM | None,
    max_filings: int,
    today: date | None,
    use_ocr: bool,
) -> Answer:
    llm = llm or get_llm()
    settings = get_settings()
    store = store or DocumentStore(Path(settings.cache_dir) / "documents")

    # 1. plan
    run.emit("plan", "Reading the question")
    started = time.perf_counter()
    planned = await plan_question(question, today=today, llm=llm)
    run.add_time("plan", started)
    plan = planned.data
    run.calls.append(_call("plan", "fast", planned))
    run.emit("plan", f"{plan.intent}, {plan.period.kind}", plan=plan.model_dump(mode="json"))
    if not plan.answerable_in_principle:
        return run.finish(
            Answer(status="not_answerable", text=plan.unanswerable_reason or "", plan=plan)
        )

    # 2. route: registers first, no filing
    run.emit("route", "Checking whether the registers can answer")
    started = time.perf_counter()
    route = await route_question(client, company_number, plan, question=question, today=today)
    run.add_time("route", started)
    run.emit("route", route.route, route=route.route)
    if route.route == "refused":
        return run.finish(Answer(status="refused", text=route.reason or "", plan=plan))
    if route.answered:
        return run.finish(answer_from_route(route, plan))

    # 3. select filings
    run.emit("select", "Choosing the filings to read")
    started = time.perf_counter()
    selection = await select_filings(
        client, company_number, plan, question=question, tiebreaker=llm_tiebreaker(llm), today=today
    )
    run.add_time("select", started)
    run.emit(
        "select",
        f"{len(selection.selected)} filings chosen",
        filings=[
            {
                "transaction_id": s.filing.transaction_id,
                "as_at": s.as_at.isoformat(),
                "rank": s.rank,
            }
            for s in selection.selected
        ],
    )
    if not selection.selected:
        return run.finish(_nothing_to_read(plan, selection, route.reason))

    # 4. figures from iXBRL tags
    figures: list[FilingFigures] = []
    if plan.intent == "financial_figure":
        run.emit("figures", "Reading the tagged figures")
        started = time.perf_counter()
        figures = await read_figures(client, store, company_number, plan, selection)
        run.add_time("figures", started)
        run.filings_read.extend(
            FilingRead(
                transaction_id=f.transaction_id,
                as_at=f.as_at.isoformat(),
                method="ixbrl",
                note=f.result.reason if f.result else f.error,
            )
            for f in figures
        )
        if (tagged := answer_from_figures(figures, plan)) is not None:
            run.emit("figures", "Found in the iXBRL tags", found=True)
            return run.finish(tagged)
        if (absent := not_in_filing_answer(figures, plan)) is not None:
            return run.finish(absent)
        run.emit("figures", "Not in the tags; the PDF has to be read", found=False)

    # 5-7. read the PDFs, best filing first
    tools = tools or default_tools(client, store, settings, use_ocr=use_ocr)
    target = target_for(plan)
    candidates = _pdf_candidates(selection, figures)
    if target is None or not candidates:
        return run.finish(_nothing_to_read(plan, selection, route.reason, tried=0))

    unverified: Answer | None = None
    tried = 0
    for filing in candidates[:max_filings]:
        tried += 1
        outcome = await _read_filing(
            run, tools, company_number, filing, target, plan, question, llm
        )
        if outcome is None:
            continue
        if outcome.status == "answered":
            return run.finish(outcome)
        if outcome.status == "unverified" and unverified is None:
            unverified = outcome
    if unverified is not None:
        return run.finish(unverified)
    return run.finish(_nothing_to_read(plan, selection, route.reason, tried=tried, read=run))


async def _read_filing(
    run: _Run,
    tools: PipelineTools,
    company_number: str,
    filing: SelectedFiling,
    target: TriageTarget,
    plan: QuestionPlan,
    question: str,
    llm: LLM,
) -> Answer | None:
    """Triage, extract and answer from one filing; None when it could not be read at all."""
    tid = filing.filing.transaction_id
    label = filing_label(filing)
    read = FilingRead(transaction_id=tid, as_at=filing.as_at.isoformat(), method="pdf")
    run.filings_read.append(read)

    try:
        path, document_id = await tools.fetch_pdf(company_number, tid)
    except Exception as exc:  # noqa: BLE001  one unreadable filing must not stop the next
        read.note = f"The PDF could not be fetched: {exc}"
        run.emit("triage", f"{label}: no PDF", transaction_id=tid)
        return None

    run.emit("triage", f"Looking for the right pages: {label}", transaction_id=tid)
    started = time.perf_counter()
    outcome = await asyncio.to_thread(tools.triage, path, target, run.cancel)
    run.add_time("triage", started)
    if not outcome.found:
        read.note = "No page looked likely to hold the answer."
        run.emit("triage", read.note, transaction_id=tid, pages=[])
        return None
    run.emit(
        "triage",
        f"Pages {', '.join(map(str, outcome.pages))} look relevant",
        transaction_id=tid,
        pages=outcome.pages,
        strategy=outcome.chosen_by,
    )

    run.emit("extract", f"Reading pages {', '.join(map(str, outcome.pages))}", transaction_id=tid)
    loop = asyncio.get_running_loop()

    def progress(stage: str, message: str, done: int | None, total: int | None) -> None:
        # Called on the worker thread; events go out on the loop thread.
        loop.call_soon_threadsafe(
            lambda: run.emit("extract", message, stage=stage, done=done, total=total)
        )

    started = time.perf_counter()
    extraction = await asyncio.to_thread(
        tools.extract, path, document_id, outcome.pages, progress, run.cancel
    )
    run.add_time("extract", started)

    ranked = [c.page for c in outcome.candidates]
    sources = build_sources(filing, document_id, extraction.pages, ranked)
    read.pages = [s.page for s in sources]
    if not sources:
        read.note = "The pages chosen had no readable text."
        return None

    run.emit("answer", "Answering from the pages", transaction_id=tid, pages=read.pages)
    started = time.perf_counter()
    page_answer = await answer_from_pages(question, plan, sources, llm=llm)
    run.add_time("answer", started)
    if page_answer.call:
        run.calls.append(page_answer.call)
    page_answer.answer.caveats.extend(extraction.notes)
    if page_answer.answer.status == "not_found":
        read.note = page_answer.answer.text
        return None
    return page_answer.answer


def _pdf_candidates(
    selection: FilingSelection, figures: list[FilingFigures]
) -> list[SelectedFiling]:
    """The filings worth opening as PDF, in selection order.

    Not those whose tags already settled the matter: one with a figure for the period was used,
    one that says the figure is absent will not have it in the PDF either."""
    settled = {
        f.transaction_id
        for f in figures
        if f.result is not None and f.result.status in ("found", "not_in_filing")
    }
    return [
        s
        for s in selection.selected
        if s.filing.transaction_id not in settled and s.has_pdf is not False
    ]


def _call(step: str, alias: str, reply) -> LLMCall:  # type: ignore[no-untyped-def]
    c = reply.call
    return LLMCall(
        step=step,
        alias=alias,
        model=c.model,
        prompt_tokens=c.usage.prompt_tokens,
        completion_tokens=c.usage.completion_tokens,
        cost_usd=c.cost_usd,
        seconds=round(c.seconds, 3),
    )


def _nothing_to_read(
    plan: QuestionPlan,
    selection: FilingSelection,
    reason: str | None,
    *,
    tried: int | None = None,
    read: _Run | None = None,
) -> Answer:
    """No answer was found: say what was looked at, so it is never a bare 'I don't know'."""
    if not selection.selected:
        text = "No filing of this company looks like it covers that question."
    elif tried == 0:
        text = "The filings that might cover that have no readable document."
    else:
        read_lines = [
            f"{f.transaction_id} (to {f.as_at})" + (f": {f.note}" if f.note else "")
            for f in (read.filings_read if read else [])
            if f.method == "pdf"
        ]
        text = (
            f"I read {tried} filing{'s' if tried != 1 else ''} "
            f"and did not find it in them ({'; '.join(read_lines)}). "
            "That does not mean it is not in other filings."
        )
    caveats = list(selection.notes)
    if reason:
        caveats.insert(0, reason)
    return Answer(status="not_found", text=text, caveats=caveats, plan=plan)


__all__ = ["DEFAULT_MAX_FILINGS", "PipelineTools", "answer_question", "default_tools"]
