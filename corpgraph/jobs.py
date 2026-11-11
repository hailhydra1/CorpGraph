"""A small in-process job queue with progress events.

Extraction can take minutes (OCR and table recognition on a CPU), so a request must not hold a
connection open on it and the UI wants to show what is happening. `JobQueue.submit` takes a
plain function, runs it on a worker thread (the work is CPU-bound and blocking) and records
`JobEvent`s as it reports progress. Anyone can `stream` a job's events, from the start or from
where they left off, whether it is running or already finished, which is what the SSE endpoint
of 7.2 will do.

Deliberately small: jobs live in memory, so a restart forgets them (10.1 makes the queue survive
restarts; extracted pages are already cached on disk, so a re-run is quick). Only `workers` jobs
run at once; the default of 1 is right for Docling, which already uses all cores for one job.
"""

import asyncio
import itertools
import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel

log = logging.getLogger(__name__)

T = TypeVar("T")

JobStatus = Literal["queued", "running", "done", "failed"]
EventKind = Literal["queued", "started", "progress", "done", "failed"]


class JobEvent(BaseModel):
    job_id: str
    seq: int
    kind: EventKind
    stage: str = ""
    message: str = ""
    done: int | None = None
    total: int | None = None
    at: float


class JobFailedError(Exception):
    """The job's function raised; the original error is the cause."""


class Progress:
    """What a job's function calls to report progress. Safe to call from the worker thread."""

    def __init__(self, job: "Job[Any]", loop: asyncio.AbstractEventLoop) -> None:
        self._job = job
        self._loop = loop

    def __call__(
        self, stage: str, message: str = "", done: int | None = None, total: int | None = None
    ) -> None:
        self._loop.call_soon_threadsafe(self._job._emit, "progress", stage, message, done, total)


class Job(Generic[T]):
    def __init__(self, job_id: str, key: str | None, label: str) -> None:
        self.id = job_id
        self.key = key
        self.label = label
        self.status: JobStatus = "queued"
        self.result: T | None = None
        self.error: str | None = None
        self.events: list[JobEvent] = []
        self._changed = asyncio.Event()

    @property
    def finished(self) -> bool:
        return self.status in ("done", "failed")

    def _emit(
        self,
        kind: EventKind,
        stage: str = "",
        message: str = "",
        done: int | None = None,
        total: int | None = None,
    ) -> None:
        self.events.append(
            JobEvent(
                job_id=self.id,
                seq=len(self.events),
                kind=kind,
                stage=stage,
                message=message,
                done=done,
                total=total,
                at=time.time(),
            )
        )
        if kind in ("done", "failed"):
            self.status = kind
        elif kind == "started":
            self.status = "running"
        changed, self._changed = self._changed, asyncio.Event()
        changed.set()

    async def stream(self, after: int = 0) -> AsyncIterator[JobEvent]:
        """Events with seq >= `after`, then new ones as they happen, until the job finishes."""
        index = after
        while True:
            while index < len(self.events):
                yield self.events[index]
                index += 1
            if self.finished:
                return
            await self._changed.wait()

    async def wait(self) -> T:
        """The job's result; raises JobFailedError when it failed."""
        async for _ in self.stream(len(self.events)):
            pass
        if self.status == "failed":
            raise JobFailedError(self.error)
        return self.result  # type: ignore[return-value]


class JobQueue:
    def __init__(self, workers: int = 1, keep: int = 100) -> None:
        if workers < 1:
            raise ValueError("workers must be at least 1")
        self._workers = workers
        self._keep = keep
        self._jobs: dict[str, Job[Any]] = {}
        self._queue: asyncio.Queue[tuple[Job[Any], Callable[[Progress], Any]]] | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._ids = itertools.count(1)

    def submit(
        self, work: Callable[[Progress], T], *, key: str | None = None, label: str = ""
    ) -> Job[T]:
        """Queue `work(progress)`. A job with the same `key` that is still queued or running is
        returned instead of starting a second one, so two requests for the same pages share one
        extraction. Must be called from the event loop."""
        if key is not None:
            for existing in self._jobs.values():
                if existing.key == key and not existing.finished:
                    return existing
        loop = asyncio.get_running_loop()
        if self._queue is None:
            self._queue = asyncio.Queue()
            self._tasks = [loop.create_task(self._worker()) for _ in range(self._workers)]
        job: Job[T] = Job(f"job-{next(self._ids)}", key, label)
        self._jobs[job.id] = job
        self._forget_old()
        job._emit("queued", message=label)
        self._queue.put_nowait((job, work))
        return job

    def get(self, job_id: str) -> Job[Any] | None:
        return self._jobs.get(job_id)

    async def _worker(self) -> None:
        assert self._queue is not None
        loop = asyncio.get_running_loop()
        while True:
            job, work = await self._queue.get()
            job._emit("started")
            try:
                job.result = await asyncio.to_thread(work, Progress(job, loop))
            except Exception as exc:  # noqa: BLE001 - whatever the work raised is the job's error
                log.warning("%s failed: %s", job.id, exc, exc_info=True)
                job.error = f"{type(exc).__name__}: {exc}"
                job._emit("failed", message=job.error)
            else:
                job._emit("done")
            finally:
                self._queue.task_done()

    def _forget_old(self) -> None:
        finished = [j for j in self._jobs.values() if j.finished]
        for job in finished[: max(0, len(finished) - self._keep)]:
            del self._jobs[job.id]

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
        self._queue = None
