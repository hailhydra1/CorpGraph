import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from corpgraph.ch.cache import ResponseCache
from corpgraph.ch.ratelimit import RateLimiter
from corpgraph.config import Settings

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class CompaniesHouseError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class AuthError(CompaniesHouseError):
    """401/403: the API key is missing, invalid or not allowed to see the resource."""


class NotFoundError(CompaniesHouseError):
    """404: the company or resource does not exist."""


class RateLimitedError(CompaniesHouseError):
    """429 persisted after all retries."""


class CompaniesHouseClient:
    """Async Companies House public data API client.

    Auth is HTTP Basic with the API key as the username and a blank password. Every request goes
    through the cache (200 responses only), then the client-side rate limiter, then a retry loop
    that backs off on 429, 5xx and transport errors.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.company-information.service.gov.uk",
        *,
        cache: ResponseCache | None = None,
        limiter: RateLimiter | None = None,
        cache_ttl: float = 24 * 3600,
        max_retries: int = 4,
        backoff_base: float = 1.0,
        backoff_max: float = 60.0,
        timeout: float = 30.0,
        record_dir: str | Path | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if not api_key:
            raise ValueError("A Companies House API key is required (CORPGRAPH_CH_API_KEY)")
        self._http = httpx.AsyncClient(
            base_url=base_url,
            auth=httpx.BasicAuth(api_key, ""),
            timeout=timeout,
            transport=transport,
        )
        self._cache = cache
        self._limiter = limiter
        self._cache_ttl = cache_ttl
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._backoff_max = backoff_max
        self._record_dir = Path(record_dir) if record_dir else None
        self._sleep = sleep

    @classmethod
    def from_settings(cls, settings: Settings, **overrides: Any) -> "CompaniesHouseClient":
        kwargs: dict[str, Any] = {
            "cache": ResponseCache(Path(settings.cache_dir) / "ch_responses.sqlite"),
            "limiter": RateLimiter(settings.ch_rate_limit_requests, settings.ch_rate_limit_window),
            "cache_ttl": settings.ch_cache_ttl,
            "record_dir": settings.ch_record_fixtures_dir or None,
        }
        kwargs.update(overrides)
        return cls(settings.ch_api_key.get_secret_value(), settings.ch_api_base_url, **kwargs)

    async def __aenter__(self) -> "CompaniesHouseClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()
        if self._cache is not None:
            self._cache.close()

    async def get_json(
        self,
        path: str,
        params: Mapping[str, Any] | None = None,
        *,
        ttl: float | None = None,
    ) -> Any:
        """GET `path` and return the decoded JSON body, using the cache where possible."""
        key = self._cache_key(path, params)
        if self._cache is not None:
            cached = self._cache.get(key)
            if cached is not None:
                return cached

        data = await self._request(path, params)

        if self._cache is not None:
            self._cache.set(key, data, self._cache_ttl if ttl is None else ttl)
        if self._record_dir is not None:
            self._record(key, data)
        return data

    async def _request(self, path: str, params: Mapping[str, Any] | None) -> Any:
        last_status: int | None = None
        for attempt in range(self._max_retries + 1):
            if self._limiter is not None:
                await self._limiter.acquire()
            try:
                response = await self._http.get(path, params=params)
            except httpx.TransportError as exc:
                if attempt == self._max_retries:
                    raise CompaniesHouseError(f"Network error calling {path}: {exc}") from exc
                await self._sleep(self._backoff(attempt, None))
                continue

            status = response.status_code
            if status == 200:
                return response.json()
            if status in (401, 403):
                raise AuthError(f"{status} from Companies House for {path}", status)
            if status == 404:
                raise NotFoundError(f"Not found: {path}", status)
            if status not in RETRYABLE_STATUS:
                raise CompaniesHouseError(f"Unexpected {status} for {path}", status)

            last_status = status
            if attempt < self._max_retries:
                await self._sleep(self._backoff(attempt, response.headers.get("Retry-After")))

        if last_status == 429:
            raise RateLimitedError(f"Still rate limited after retries: {path}", 429)
        raise CompaniesHouseError(f"{last_status} from Companies House for {path}", last_status)

    def _backoff(self, attempt: int, retry_after: str | None) -> float:
        # Companies House documents no Retry-After, but honour one if it ever appears.
        if retry_after is not None:
            try:
                return min(float(retry_after), self._backoff_max)
            except ValueError:
                pass
        return min(self._backoff_base * 2**attempt, self._backoff_max)

    @staticmethod
    def _cache_key(path: str, params: Mapping[str, Any] | None) -> str:
        query = urlencode(sorted((params or {}).items()))
        return f"{path}?{query}" if query else path

    def _record(self, key: str, data: Any) -> None:
        """Save a response as a test fixture. Only the body is stored, never the API key."""
        assert self._record_dir is not None
        self._record_dir.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", key.strip("/")) + ".json"
        (self._record_dir / name).write_text(json.dumps(data, indent=2), encoding="utf-8")
