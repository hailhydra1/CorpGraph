"""Server-sent events for the Q&A pipeline (7.2).

`stream_answer` runs the pipeline as a task and turns what it reports into an event stream:

    event: step     data: a PipelineEvent (plan, route, select, figures, triage, extract, ...)
    event: answer   data: the finished Answer; always the last event of a good run
    event: error    data: {"status": 502, "detail": "..."}; the last event of a failed run

Between events, a comment line (": keep-alive") goes out every few seconds, because a scanned
filing can take minutes and a proxy or browser may drop a connection that is silent that long.
If the client goes away the generator is cancelled and the pipeline task is cancelled with it.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable

from corpgraph.ch import CompaniesHouseError, NotFoundError, RateLimitedError
from corpgraph.llm import LLMConfigError, LLMError
from corpgraph.models.answer import Answer, PipelineEvent

log = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 10.0

RunFn = Callable[[Callable[[PipelineEvent], None]], Awaitable[Answer]]


def sse_event(event: str, data: str) -> str:
    """One event in the wire format. `data` must be one line (JSON is)."""
    return f"event: {event}\ndata: {data}\n\n"


def describe_error(exc: BaseException) -> tuple[int, str]:
    """An HTTP-style status and a message that is safe to show. Upstream error text is never
    passed on: it can name keys, models or quota."""
    if isinstance(exc, NotFoundError):
        return 404, "Companies House has no company with that number."
    if isinstance(exc, ValueError):
        return 422, str(exc)
    if isinstance(exc, (LLMError, LLMConfigError)):
        return (
            503,
            "No language model could answer just now (usually a rate limit). Try again soon.",
        )
    if isinstance(exc, RateLimitedError):
        return 503, "Companies House is rate limiting us; retry later."
    if isinstance(exc, CompaniesHouseError):
        return 502, "Companies House request failed."
    return 500, "The question could not be answered."


async def stream_answer(run: RunFn, *, heartbeat: float = HEARTBEAT_SECONDS) -> AsyncIterator[str]:
    queue: asyncio.Queue[PipelineEvent | None] = asyncio.Queue()
    # on_event is called on the event loop thread (the pipeline guarantees it), so no locking.
    task = asyncio.ensure_future(run(queue.put_nowait))
    task.add_done_callback(lambda _: queue.put_nowait(None))
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), heartbeat)
            except TimeoutError:
                yield ": keep-alive\n\n"
                continue
            if item is None:
                break
            yield sse_event("step", item.model_dump_json())
        if task.cancelled():
            yield sse_event(
                "error", json.dumps({"status": 500, "detail": "The question was stopped."})
            )
        elif (exc := task.exception()) is not None:
            status, detail = describe_error(exc)
            if status == 500:
                log.error("question failed", exc_info=exc)
            yield sse_event("error", json.dumps({"status": status, "detail": detail}))
        else:
            yield sse_event("answer", task.result().model_dump_json())
    finally:
        if not task.done():
            task.cancel()
