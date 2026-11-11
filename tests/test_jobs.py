import asyncio
import threading
import time

import pytest

from corpgraph.jobs import JobFailedError, JobQueue


async def _collect(job, after=0):
    return [e async for e in job.stream(after)]


async def test_job_runs_off_the_loop_and_reports_progress_in_order():
    queue = JobQueue()
    main_thread = threading.get_ident()
    seen = {}

    def work(progress):
        seen["thread"] = threading.get_ident()
        for i in range(1, 4):
            progress("convert", f"page {i}", i, 3)
        return "result"

    job = queue.submit(work, label="demo")
    events = await _collect(job)
    await queue.close()

    assert seen["thread"] != main_thread
    assert [e.kind for e in events] == [
        "queued",
        "started",
        "progress",
        "progress",
        "progress",
        "done",
    ]
    assert [e.seq for e in events] == list(range(6))
    assert [(e.done, e.total) for e in events if e.kind == "progress"] == [(1, 3), (2, 3), (3, 3)]
    assert events[0].message == "demo"
    assert job.status == "done"
    assert job.result == "result"


async def test_stream_replays_a_finished_job_and_resumes_from_a_position():
    queue = JobQueue()
    job = queue.submit(lambda progress: progress("a", "one") or 7)
    assert await job.wait() == 7

    everything = await _collect(job)
    later = await _collect(job, after=2)
    await queue.close()

    assert [e.kind for e in everything] == ["queued", "started", "progress", "done"]
    assert later == everything[2:]


async def test_failed_job_records_the_error_and_wait_raises():
    queue = JobQueue()

    def work(progress):
        raise RuntimeError("model download failed")

    job = queue.submit(work)
    with pytest.raises(JobFailedError, match="model download failed"):
        await job.wait()
    events = await _collect(job)
    await queue.close()

    assert job.status == "failed"
    assert events[-1].kind == "failed"
    assert "RuntimeError: model download failed" in events[-1].message


async def test_a_failed_job_does_not_stop_the_queue():
    queue = JobQueue()

    def bad(progress):
        raise ValueError("boom")

    first = queue.submit(bad)
    second = queue.submit(lambda progress: "fine")
    with pytest.raises(JobFailedError):
        await first.wait()
    assert await second.wait() == "fine"
    await queue.close()


async def test_one_worker_runs_jobs_one_at_a_time_in_order():
    queue = JobQueue(workers=1)
    log = []
    gate = threading.Event()

    def make(name):
        def work(progress):
            log.append(f"start {name}")
            if name == "a":
                gate.wait(2)
            log.append(f"end {name}")

        return work

    a = queue.submit(make("a"))
    b = queue.submit(make("b"))
    await asyncio.sleep(0.1)
    assert log == ["start a"]  # b waits while a is running
    assert b.status == "queued"
    gate.set()
    await a.wait()
    await b.wait()
    await queue.close()

    assert log == ["start a", "end a", "start b", "end b"]


async def test_two_workers_run_two_jobs_at_once():
    queue = JobQueue(workers=2)
    both_running = threading.Barrier(2, timeout=2)

    def work(progress):
        both_running.wait()  # only passes if the other job is running at the same time
        return True

    a = queue.submit(work)
    b = queue.submit(work)
    assert await a.wait() and await b.wait()
    await queue.close()


async def test_same_key_while_unfinished_shares_one_job_but_not_after_it_finished():
    queue = JobQueue()
    release = threading.Event()
    runs = []

    def work(progress):
        runs.append(1)
        release.wait(2)
        return len(runs)

    first = queue.submit(work, key="doc:1,2")
    again = queue.submit(work, key="doc:1,2")
    other = queue.submit(lambda p: "x", key="doc:3")
    assert again is first
    assert other is not first
    release.set()
    assert await first.wait() == 1
    await other.wait()

    rerun = queue.submit(work, key="doc:1,2")
    assert rerun is not first
    await rerun.wait()
    await queue.close()
    assert len(runs) == 2


async def test_finished_jobs_are_forgotten_beyond_keep_but_unfinished_are_not():
    queue = JobQueue(keep=2)
    jobs = [queue.submit(lambda p: None) for _ in range(5)]
    for job in jobs:
        await job.wait()
    queue.submit(lambda p: None)  # triggers the sweep

    assert queue.get(jobs[0].id) is None
    assert queue.get(jobs[4].id) is jobs[4]
    await queue.close()


async def test_progress_from_a_thread_is_never_lost_before_done():
    queue = JobQueue()

    def work(progress):
        for i in range(200):
            progress("convert", "", i, 200)
            if i % 50 == 0:
                time.sleep(0.001)

    job = queue.submit(work)
    events = await _collect(job)
    await queue.close()

    assert sum(1 for e in events if e.kind == "progress") == 200
    assert events[-1].kind == "done"


def test_workers_must_be_positive():
    with pytest.raises(ValueError):
        JobQueue(workers=0)
