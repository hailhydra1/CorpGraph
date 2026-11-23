"""Stopping blocking work that runs on a worker thread (7.2).

A question's triage and extraction run in threads (`asyncio.to_thread`). Cancelling the asyncio
task stops waiting for the thread but not the thread itself, so an abandoned question would go on
OCR-ing a 236-page scan for minutes. The pipeline therefore hands those steps a `threading.Event`
and sets it when the question is cancelled; they call `check` between units of work (an OCR'd
page, a chunk of Docling pages) and stop with `Cancelled`. A unit already under way finishes: it
cannot be interrupted, and its result is cached or dropped."""

import threading


class Cancelled(Exception):
    """The question was cancelled while this step was running."""


def check(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled
