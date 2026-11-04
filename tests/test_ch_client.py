import base64
import json

import httpx
import pytest

from corpgraph.ch import (
    AuthError,
    CompaniesHouseClient,
    CompaniesHouseError,
    NotFoundError,
    RateLimitedError,
    RateLimiter,
    ResponseCache,
)


class Clock:
    """Fake clock whose `sleep` advances time instead of waiting."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make_client(handler, clock=None, **kwargs) -> CompaniesHouseClient:
    clock = clock or Clock()
    return CompaniesHouseClient(
        "test-key",
        "https://ch.test",
        transport=httpx.MockTransport(handler),
        sleep=clock.sleep,
        **kwargs,
    )


def ok(body=None):
    return httpx.Response(200, json=body or {"ok": True})


# --- auth ---------------------------------------------------------------------------------


async def test_sends_api_key_as_basic_auth_username_with_blank_password():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers["Authorization"]
        return ok()

    async with make_client(handler) as client:
        await client.get_json("/company/00000006")

    assert seen["auth"] == "Basic " + base64.b64encode(b"test-key:").decode()


def test_empty_api_key_is_rejected():
    with pytest.raises(ValueError):
        CompaniesHouseClient("")


# --- status handling ----------------------------------------------------------------------


async def test_404_raises_not_found_without_retrying():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(404)

    async with make_client(handler) as client:
        with pytest.raises(NotFoundError):
            await client.get_json("/company/nope")
    assert len(calls) == 1


async def test_401_raises_auth_error_without_retrying():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(401)

    async with make_client(handler) as client:
        with pytest.raises(AuthError):
            await client.get_json("/company/00000006")
    assert len(calls) == 1


async def test_other_4xx_raises_generic_error():
    async with make_client(lambda r: httpx.Response(400)) as client:
        with pytest.raises(CompaniesHouseError) as exc:
            await client.get_json("/search/companies")
    assert exc.value.status_code == 400


# --- retries ------------------------------------------------------------------------------


async def test_retries_429_with_exponential_backoff_then_succeeds():
    clock = Clock()
    responses = [httpx.Response(429), httpx.Response(429), ok({"n": 1})]

    async with make_client(lambda r: responses.pop(0), clock, backoff_base=1.0) as client:
        assert await client.get_json("/company/1") == {"n": 1}

    assert clock.sleeps == [1.0, 2.0]


async def test_retry_after_header_is_honoured():
    clock = Clock()
    responses = [httpx.Response(429, headers={"Retry-After": "7"}), ok()]

    async with make_client(lambda r: responses.pop(0), clock) as client:
        await client.get_json("/company/1")

    assert clock.sleeps == [7.0]


async def test_gives_up_after_max_retries_on_429():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429)

    async with make_client(handler, max_retries=2) as client:
        with pytest.raises(RateLimitedError):
            await client.get_json("/company/1")
    assert len(calls) == 3  # first try + 2 retries


async def test_retries_5xx_and_raises_after_exhaustion():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(503)

    async with make_client(handler, max_retries=1) as client:
        with pytest.raises(CompaniesHouseError) as exc:
            await client.get_json("/company/1")
    assert exc.value.status_code == 503
    assert len(calls) == 2


async def test_retries_transport_errors():
    attempts = []

    def handler(request):
        attempts.append(request)
        if len(attempts) == 1:
            raise httpx.ConnectError("boom")
        return ok()

    async with make_client(handler) as client:
        assert await client.get_json("/company/1") == {"ok": True}
    assert len(attempts) == 2


async def test_backoff_is_capped():
    clock = Clock()
    responses = [httpx.Response(503)] * 5 + [ok()]

    async with make_client(
        lambda r: responses.pop(0), clock, max_retries=5, backoff_base=10, backoff_max=25
    ) as client:
        await client.get_json("/company/1")

    assert clock.sleeps == [10, 20, 25, 25, 25]


# --- rate limiter -------------------------------------------------------------------------


async def test_limiter_allows_burst_then_waits_for_window_to_slide():
    clock = Clock()
    limiter = RateLimiter(2, 10.0, clock=clock, sleep=clock.sleep)

    await limiter.acquire()
    await limiter.acquire()
    assert clock.sleeps == []

    await limiter.acquire()  # third must wait until the first request leaves the window
    assert clock.sleeps == [10.0]


async def test_limiter_frees_slots_as_time_passes():
    clock = Clock()
    limiter = RateLimiter(1, 5.0, clock=clock, sleep=clock.sleep)

    await limiter.acquire()
    clock.now += 6
    await limiter.acquire()
    assert clock.sleeps == []


async def test_client_waits_on_limiter_between_requests():
    clock = Clock()
    limiter = RateLimiter(2, 300.0, clock=clock, sleep=clock.sleep)

    async with make_client(lambda r: ok(), clock, limiter=limiter) as client:
        for i in range(3):
            await client.get_json(f"/company/{i}")

    assert clock.sleeps == [300.0]


def test_limiter_rejects_invalid_config():
    with pytest.raises(ValueError):
        RateLimiter(0, 10)


# --- cache --------------------------------------------------------------------------------


async def test_second_identical_call_is_served_from_cache():
    calls = []

    def handler(request):
        calls.append(request)
        return ok({"name": "ACME"})

    async with make_client(handler, cache=ResponseCache()) as client:
        first = await client.get_json("/company/1")
        second = await client.get_json("/company/1")

    assert first == second == {"name": "ACME"}
    assert len(calls) == 1


async def test_cache_key_includes_query_params_regardless_of_order():
    calls = []

    def handler(request):
        calls.append(request)
        return ok()

    async with make_client(handler, cache=ResponseCache()) as client:
        await client.get_json("/search/companies", {"q": "acme", "items_per_page": 5})
        await client.get_json("/search/companies", {"items_per_page": 5, "q": "acme"})
        await client.get_json("/search/companies", {"q": "acme", "items_per_page": 10})

    assert len(calls) == 2


async def test_cache_entry_expires_after_ttl():
    clock = Clock()
    calls = []

    def handler(request):
        calls.append(request)
        return ok()

    cache = ResponseCache(clock=clock)
    async with make_client(handler, clock, cache=cache, cache_ttl=60) as client:
        await client.get_json("/company/1")
        clock.now += 59
        await client.get_json("/company/1")
        assert len(calls) == 1
        clock.now += 2
        await client.get_json("/company/1")
        assert len(calls) == 2


async def test_per_call_ttl_overrides_default():
    clock = Clock()
    calls = []

    def handler(request):
        calls.append(request)
        return ok()

    cache = ResponseCache(clock=clock)
    async with make_client(handler, clock, cache=cache, cache_ttl=60) as client:
        await client.get_json("/company/1", ttl=1000)
        clock.now += 500
        await client.get_json("/company/1")
    assert len(calls) == 1


async def test_errors_are_not_cached():
    responses = [httpx.Response(404), ok()]

    async with make_client(lambda r: responses.pop(0), cache=ResponseCache()) as client:
        with pytest.raises(NotFoundError):
            await client.get_json("/company/1")
        assert await client.get_json("/company/1") == {"ok": True}


def test_cache_persists_on_disk(tmp_path):
    path = tmp_path / "sub" / "cache.sqlite"
    first = ResponseCache(path)
    first.set("k", {"a": 1}, ttl=60)
    first.close()
    assert ResponseCache(path).get("k") == {"a": 1}


# --- record fixtures ----------------------------------------------------------------------


async def test_record_mode_writes_body_but_not_the_api_key(tmp_path):
    async with make_client(
        lambda r: ok({"company_name": "ACME"}), record_dir=tmp_path / "fx"
    ) as client:
        await client.get_json("/company/00000006")
        await client.get_json("/search/companies", {"q": "acme corp"})

    files = {p.name: p for p in (tmp_path / "fx").iterdir()}
    assert set(files) == {"company_00000006.json", "search_companies_q_acme_corp.json"}
    for path in files.values():
        assert json.loads(path.read_text()) == {"company_name": "ACME"}
        assert "test-key" not in path.read_text()


async def test_cached_responses_are_not_re_recorded(tmp_path):
    async with make_client(
        lambda r: ok(), cache=ResponseCache(), record_dir=tmp_path / "fx"
    ) as client:
        await client.get_json("/company/1")
        (tmp_path / "fx" / "company_1.json").unlink()
        await client.get_json("/company/1")
    assert not (tmp_path / "fx" / "company_1.json").exists()
