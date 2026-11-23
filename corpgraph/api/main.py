from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from corpgraph import __version__
from corpgraph.api.sse import stream_answer
from corpgraph.ch import (
    CompaniesHouseClient,
    CompaniesHouseError,
    NotFoundError,
    RateLimitedError,
)
from corpgraph.ch.paging import PAGE_SIZE
from corpgraph.config import get_settings
from corpgraph.filings import (
    FORMATS,
    DocumentStore,
    FormatUnavailableError,
    NoDocumentError,
    fetch_filing_document,
    fetch_filing_page,
)
from corpgraph.llm import LLM, LLMConfigError, get_llm
from corpgraph.lookup import lookup_company, normalise_company_number
from corpgraph.models import (
    CompanySnapshot,
    FilingDocument,
    FilingHistory,
    LookupResult,
    OwnershipChain,
)
from corpgraph.ownership import DEFAULT_MAX_DEPTH, build_ownership_chain
from corpgraph.qa.pipeline import PipelineTools, answer_question, default_tools
from corpgraph.qa.planner import MAX_QUESTION_CHARS
from corpgraph.snapshot import build_snapshot


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
    client = getattr(app.state, "ch_client", None)
    if client is not None:
        await client.aclose()


app = FastAPI(title="CorpGraph", version=__version__, lifespan=lifespan)


async def get_ch_client(request: Request) -> CompaniesHouseClient:
    """One client for the whole app, so the response cache and rate limiter are shared.

    Created on first use rather than at startup, so `/health` works without an API key.
    """
    client = getattr(request.app.state, "ch_client", None)
    if client is None:
        settings = get_settings()
        if not settings.ch_api_key.get_secret_value():
            raise HTTPException(503, "Server has no Companies House API key (CORPGRAPH_CH_API_KEY)")
        client = request.app.state.ch_client = CompaniesHouseClient.from_settings(settings)
    return client


ChClient = Annotated[CompaniesHouseClient, Depends(get_ch_client)]


def get_document_store(request: Request) -> DocumentStore:
    store = getattr(request.app.state, "document_store", None)
    if store is None:
        store = request.app.state.document_store = DocumentStore(
            Path(get_settings().cache_dir) / "documents"
        )
    return store


Documents = Annotated[DocumentStore, Depends(get_document_store)]


def get_pipeline_tools(request: Request, client: ChClient, store: Documents) -> PipelineTools:
    """Triage and extraction for questions, built once: the OCR and Docling models load on first
    use and are then shared by every question."""
    tools = getattr(request.app.state, "pipeline_tools", None)
    if tools is None:
        tools = request.app.state.pipeline_tools = default_tools(client, store)
    return tools


Tools = Annotated[PipelineTools, Depends(get_pipeline_tools)]


def get_question_llm() -> LLM:
    try:
        return get_llm()
    except LLMConfigError:
        raise HTTPException(503, "Server has no language model key configured.") from None


Llm = Annotated[LLM, Depends(get_question_llm)]


@app.exception_handler(CompaniesHouseError)
async def companies_house_error(_: Request, exc: CompaniesHouseError) -> JSONResponse:
    # Anything not handled in a route is an upstream problem, not the caller's. The upstream
    # message is not echoed: an AuthError there would reveal key problems.
    if isinstance(exc, RateLimitedError):
        return JSONResponse({"detail": "Companies House is rate limiting us; retry later."}, 503)
    return JSONResponse({"detail": "Companies House request failed."}, 502)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/companies/search")
async def search_companies(q: str, client: ChClient, country: str | None = None) -> LookupResult:
    """Search by name. Never picks for you: pick a candidate, then GET /companies/{number}.

    No matches is a normal answer (200, status "not_found"), not an HTTP error.
    """
    result = await lookup_company(client, name=q, country=country)
    if result.status == "invalid_input":
        raise HTTPException(422, result.message)
    if result.status == "unsupported_country":
        raise HTTPException(400, result.message)
    return result


def valid_company_number(company_number: str) -> str:
    number = normalise_company_number(company_number)
    if number is None:
        raise HTTPException(
            422,
            f"'{company_number}' is not a valid company number "
            "(expected 8 digits, or 2 letters then 6 digits, e.g. SC123456).",
        )
    return number


@app.get("/companies/{company_number}")
async def get_company(company_number: str, client: ChClient) -> CompanySnapshot:
    number = valid_company_number(company_number)
    try:
        return await build_snapshot(client, number)
    except NotFoundError:
        raise HTTPException(404, f"No company with number {number}.") from None


@app.get("/companies/{company_number}/ownership")
async def get_ownership(
    company_number: str,
    client: ChClient,
    # Capped at the default: each company climbed costs about three Companies House calls, and
    # they all come out of one shared rate limit.
    max_depth: Annotated[int, Query(ge=0, le=DEFAULT_MAX_DEPTH)] = DEFAULT_MAX_DEPTH,
) -> OwnershipChain:
    """The active ownership graph above a company: nodes and edges, not a tree.

    A company with several owners, or one reached by two routes, appears once with several edges.
    """
    number = valid_company_number(company_number)
    try:
        return await build_ownership_chain(client, number, max_depth)
    except NotFoundError:
        raise HTTPException(404, f"No company with number {number}.") from None


@app.get("/companies/{company_number}/filings")
async def get_filings(
    company_number: str,
    client: ChClient,
    category: str | None = None,
    items_per_page: Annotated[int, Query(ge=1, le=PAGE_SIZE)] = 25,
    start_index: Annotated[int, Query(ge=0)] = 0,
) -> FilingHistory:
    """One page of the filing history, newest first.

    `category` is a comma-separated filter (e.g. `accounts,officers`); an unknown category gives an
    empty list. Page with `start_index` until it reaches `total_count`.
    """
    number = valid_company_number(company_number)
    categories = [c.strip() for c in (category or "").split(",") if c.strip()]
    try:
        return await fetch_filing_page(
            client,
            number,
            categories=categories,
            start_index=start_index,
            items_per_page=items_per_page,
        )
    except NotFoundError:
        raise HTTPException(404, f"No company with number {number}.") from None


@app.get("/filings/{transaction_id}")
async def get_filing(transaction_id: str, company_number: str, client: ChClient) -> FilingDocument:
    """One filing and the formats of its document, including whether it exists as iXBRL.

    A filing can only be looked up within its company, hence `company_number`.
    """
    return await _filing_document(client, company_number, transaction_id)


@app.get("/filings/{transaction_id}/document")
async def get_filing_document(
    transaction_id: str,
    company_number: str,
    client: ChClient,
    store: Documents,
    format: Literal["pdf", "xhtml"] = "pdf",
) -> FileResponse:
    """The filing's document itself: the PDF, or with `format=xhtml` the iXBRL, where it exists.

    Downloaded from Companies House on first request and served from disk after that.
    """
    found = await _filing_document(client, company_number, transaction_id)
    try:
        path = await store.get(client, found.document, format)
    except FormatUnavailableError as exc:
        raise HTTPException(406, str(exc)) from None
    except NotFoundError:
        raise HTTPException(404, "Companies House no longer has this document.") from None
    return FileResponse(
        path,
        media_type=FORMATS[format],
        filename=f"{found.filing.transaction_id}.{'pdf' if format == 'pdf' else 'xhtml'}",
        content_disposition_type="inline",
    )


async def _filing_document(
    client: CompaniesHouseClient, company_number: str, transaction_id: str
) -> FilingDocument:
    number = valid_company_number(company_number)
    try:
        return await fetch_filing_document(client, number, transaction_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    except NotFoundError:
        raise HTTPException(
            404, f"Company {number} has no filing {transaction_id} with a document."
        ) from None
    except NoDocumentError as exc:
        raise HTTPException(404, str(exc)) from None


class AskRequest(BaseModel):
    question: str


@app.post("/companies/{company_number}/ask")
async def ask_company(
    company_number: str,
    body: AskRequest,
    client: ChClient,
    store: Documents,
    tools: Tools,
    llm: Llm,
) -> StreamingResponse:
    """Answer a question about the company, streaming each step as server-sent events.

    `step` events report the pipeline as it goes (plan, route, select, figures, triage, extract,
    answer); the last event is `answer` (the Answer with its citations) or `error`. A scanned
    filing can take minutes, so read the stream, do not wait for one response. A bad number or
    question is a normal 422 before the stream starts; anything that goes wrong after that
    arrives as an `error` event, since the status line has already been sent.
    """
    number = valid_company_number(company_number)
    question = " ".join(body.question.split())
    if not question:
        raise HTTPException(422, "The question is empty.")
    if len(question) > MAX_QUESTION_CHARS:
        raise HTTPException(422, f"The question is longer than {MAX_QUESTION_CHARS} characters.")

    def run(on_event):  # type: ignore[no-untyped-def]
        return answer_question(
            client, number, question, store=store, tools=tools, llm=llm, on_event=on_event
        )

    return StreamingResponse(
        stream_answer(run),
        media_type="text/event-stream",
        # No caching, and tell nginx-style proxies not to hold the events back.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
