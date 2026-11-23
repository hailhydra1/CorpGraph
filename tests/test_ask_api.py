"""The ask endpoint and its event stream (7.2).

`stream_answer` is tested with scripted pipeline runs. The endpoint is tested through the real
pipeline on recorded Companies House data (Tesco PLC, an officers question the registers answer)
with a scripted language model and fake triage/extraction, so no network, model or PDF is used.
"""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from langsmith import tracing_context
from test_api import fixture_ch
from test_pipeline import FakeTools, make_llm
from test_planner import plan_json, reply

from corpgraph.api.main import (
    app,
    get_ch_client,
    get_document_store,
    get_pipeline_tools,
    get_question_llm,
)
from corpgraph.api.sse import describe_error, stream_answer
from corpgraph.ch import CompaniesHouseClient, NotFoundError, RateLimitedError
from corpgraph.filings import DocumentStore
from corpgraph.llm import LLMError
from corpgraph.models.answer import Answer, PipelineEvent
from corpgraph.qa.planner import MAX_QUESTION_CHARS

TESCO = "00445790"


@pytest.fixture(autouse=True)
def _isolated():
    with tracing_context(enabled=False):
        yield
    app.dependency_overrides.clear()


def parse_sse(text: str) -> list[tuple[str, dict]]:
    """[(event, data)] from an event stream; comment lines are skipped."""
    events = []
    for block in text.split("\n\n"):
        lines = [line for line in block.splitlines() if line and not line.startswith(":")]
        if not lines:
            continue
        name = next(line[7:] for line in lines if line.startswith("event: "))
        data = next(line[6:] for line in lines if line.startswith("data: "))
        events.append((name, json.loads(data)))
    return events


async def collect(run, **kwargs) -> str:
    return "".join([chunk async for chunk in stream_answer(run, **kwargs)])


def event(step: str, message: str, **data) -> PipelineEvent:
    return PipelineEvent(step=step, message=message, data=data)


# -- stream_answer ------------------------------------------------------------------------------


async def test_steps_come_in_order_then_the_answer():
    async def run(on_event):
        on_event(event("plan", "Reading the question"))
        await asyncio.sleep(0)
        on_event(event("route", "officers", route="officers"))
        return Answer(status="answered", text="12 officers.")

    events = parse_sse(await collect(run))
    assert [name for name, _ in events] == ["step", "step", "answer"]
    assert events[0][1] == {"step": "plan", "message": "Reading the question", "data": {}}
    assert events[1][1]["data"] == {"route": "officers"}
    assert events[2][1]["status"] == "answered" and events[2][1]["text"] == "12 officers."


async def test_events_reported_just_before_the_run_ends_are_not_lost():
    async def run(on_event):
        for i in range(50):
            on_event(event("extract", f"page {i}"))
        return Answer(status="answered", text="x")

    events = parse_sse(await collect(run))
    assert [d["message"] for n, d in events if n == "step"] == [f"page {i}" for i in range(50)]
    assert events[-1][0] == "answer"


async def test_a_silent_run_gets_keep_alive_comments_that_a_client_can_ignore():
    async def run(on_event):
        await asyncio.sleep(0.12)
        return Answer(status="answered", text="x")

    text = await collect(run, heartbeat=0.02)
    assert text.count(": keep-alive") >= 2
    assert [name for name, _ in parse_sse(text)] == ["answer"]


@pytest.mark.parametrize(
    ("exc", "status"),
    [
        (NotFoundError("no"), 404),
        (ValueError("The question is empty."), 422),
        (LLMError("groq key sk-SECRET rate limited"), 503),
        (RateLimitedError("slow down"), 503),
        (RuntimeError("database password is hunter2"), 500),
    ],
)
async def test_a_failure_is_the_last_event_with_a_status_and_no_internal_detail(exc, status):
    async def run(on_event):
        on_event(event("plan", "Reading the question"))
        raise exc

    text = await collect(run)
    events = parse_sse(text)
    assert [name for name, _ in events] == ["step", "error"]
    assert events[1][1]["status"] == status
    assert "SECRET" not in text and "hunter2" not in text and "sk-" not in text


def test_describe_error_passes_a_value_error_message_only():
    assert describe_error(ValueError("The question is empty.")) == (422, "The question is empty.")


async def test_a_client_that_goes_away_cancels_the_pipeline():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def run(on_event):
        on_event(event("plan", "Reading the question"))
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return Answer(status="answered", text="x")

    stream = stream_answer(run)
    first = await stream.__anext__()
    assert first.startswith("event: step")
    await started.wait()
    await stream.aclose()  # what Starlette does when the connection drops
    await asyncio.wait_for(cancelled.wait(), 1)


# -- the endpoint -------------------------------------------------------------------------------


def make_app(tmp_path, llm, tools=None) -> TestClient:
    ch = CompaniesHouseClient(
        "test-key", "https://ch.test", transport=httpx.MockTransport(fixture_ch), max_retries=0
    )
    app.dependency_overrides[get_ch_client] = lambda: ch
    app.dependency_overrides[get_document_store] = lambda: DocumentStore(tmp_path / "documents")
    app.dependency_overrides[get_pipeline_tools] = lambda: (tools or FakeTools()).tools()
    app.dependency_overrides[get_question_llm] = lambda: llm
    return TestClient(app)


def officers_plan() -> dict:
    return plan_json(
        intent="officers",
        period={"kind": "date", "year": None, "end_year": None, "as_of": "2014-03-01"},
        ownership_focus=None,
    )


def test_a_question_the_registers_answer_streams_every_step_then_the_cited_answer(tmp_path):
    llm, provider = make_llm({"groq/openai/gpt-oss-20b": [reply(officers_plan())]})
    tools = FakeTools()
    client = make_app(tmp_path, llm, tools)

    response = client.post(
        f"/companies/{TESCO}/ask", json={"question": "Who were the directors on 1 March 2014?"}
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    events = parse_sse(response.text)
    steps = [d["step"] for n, d in events if n == "step"]
    assert steps == ["plan", "plan", "route", "route", "done"]
    name, answer = events[-1]
    assert name == "answer"
    assert answer["status"] == "answered" and answer["method"] == "register"
    assert "12 officers in office on 2014-03-01" in answer["text"]
    assert answer["citations"][0]["kind"] == "register"
    # A register answer never opens a filing.
    assert tools.downloaded == [] and tools.triaged == [] and tools.extracted == []
    assert len(provider.calls) == 1


def test_the_company_number_is_normalised_and_a_bad_one_is_422_before_any_stream(tmp_path):
    llm, provider = make_llm({"groq/openai/gpt-oss-20b": []})
    client = make_app(tmp_path, llm)
    response = client.post("/companies/not-a-number/ask", json={"question": "Who owns it?"})
    assert response.status_code == 422
    assert "valid company number" in response.json()["detail"]
    assert provider.calls == []


@pytest.mark.parametrize("question", ["", "   \n\t ", "x" * (MAX_QUESTION_CHARS + 1)])
def test_an_empty_or_oversized_question_is_422_and_no_model_is_called(tmp_path, question):
    llm, provider = make_llm({"groq/openai/gpt-oss-20b": []})
    client = make_app(tmp_path, llm)
    response = client.post(f"/companies/{TESCO}/ask", json={"question": question})
    assert response.status_code == 422
    assert provider.calls == []


def test_a_missing_question_field_is_422(tmp_path):
    llm, _ = make_llm({"groq/openai/gpt-oss-20b": []})
    client = make_app(tmp_path, llm)
    assert client.post(f"/companies/{TESCO}/ask", json={}).status_code == 422


def test_an_unknown_company_is_an_error_event_with_404(tmp_path):
    llm, _ = make_llm({"groq/openai/gpt-oss-20b": [reply(officers_plan())]})
    client = make_app(tmp_path, llm)
    response = client.post("/companies/99999999/ask", json={"question": "Who were the directors?"})
    assert response.status_code == 200  # the stream had started: the failure is an event
    events = parse_sse(response.text)
    assert events[-1][0] == "error" and events[-1][1]["status"] == 404


def test_every_model_failing_is_an_error_event_that_says_try_again(tmp_path):
    # Neither model returns a usable plan, so the run ends in an LLMError.
    llm, _ = make_llm(
        {"groq/openai/gpt-oss-20b": [reply("no")], "gemini/gemini-3.5-flash": [reply("no")]}
    )
    client = make_app(tmp_path, llm)
    response = client.post(f"/companies/{TESCO}/ask", json={"question": "Who were the directors?"})
    events = parse_sse(response.text)
    assert events[-1][0] == "error"
    assert events[-1][1]["status"] == 503
    assert "try again" in events[-1][1]["detail"].lower()
