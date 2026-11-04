import asyncio
import json
import os
import re
import uuid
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


class NotAcceptableError(CompaniesHouseError):
    """406: the document does not exist in the requested format."""


class _Retry(Exception):
    """A download attempt that may work if tried again."""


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
        document_base_url: str = "https://document-api.company-information.service.gov.uk",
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
        self._document_base_url = document_base_url.rstrip("/")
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
            "document_base_url": settings.ch_document_api_base_url,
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

    async def get_document_json(self, document_id: str) -> Any:
        """The Document API metadata for one document: its formats, page count and so on."""
        return await self.get_json(f"{self._document_base_url}/document/{document_id}")

    async def download_document(self, document_id: str, content_type: str, dest: Path) -> int:
        """Save one rendition of a document (e.g. "application/pdf") to `dest`; returns its size.

        The Document API answers 302 to a short-lived pre-signed S3 URL. That second request is
        made without our credentials (S3 refuses a request that carries two kinds of auth, and the
        key has no business leaving Companies House). The file is written beside `dest` and moved
        into place, so `dest` never holds a partial download. Raises NotAcceptableError if the
        document has no such format and NotFoundError if there is no such document.
        """
        tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.part")
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            for attempt in range(self._max_retries + 1):
                response = await self._fetch(
                    f"{self._document_base_url}/document/{document_id}/content",
                    None,
                    headers={"Accept": content_type},
                    accept=frozenset({302}),
                )
                location = response.headers.get("Location")
                if not location:
                    raise CompaniesHouseError(f"No download location for document {document_id}")
                try:
                    size = await self._save(location, tmp)
                except _Retry as exc:
                    if attempt == self._max_retries:
                        raise CompaniesHouseError(f"Download failed: {exc}") from exc
                    await self._sleep(self._backoff(attempt, None))
                    continue
                os.replace(tmp, dest)
                return size
            raise AssertionError("unreachable")
        finally:
            tmp.unlink(missing_ok=True)

    async def _save(self, url: str, dest: Path) -> int:
        try:
            async with self._http.stream("GET", url, auth=None) as response:
                if response.status_code != 200:
                    if response.status_code in RETRYABLE_STATUS:
                        raise _Retry(f"{response.status_code} from storage")
                    raise CompaniesHouseError(
                        f"Unexpected {response.status_code} from document storage",
                        response.status_code,
                    )
                size = 0
                with dest.open("wb") as out:
                    async for chunk in response.aiter_raw():
                        out.write(chunk)
                        size += len(chunk)
        except httpx.TransportError as exc:
            raise _Retry(str(exc)) from exc
        expected = response.headers.get("Content-Length")
        if expected is not None and int(expected) != size:
            raise _Retry(f"got {size} of {expected} bytes")
        return size

    async def _request(self, path: str, params: Mapping[str, Any] | None) -> Any:
        return (await self._fetch(path, params)).json()

    async def _fetch(
        self,
        path: str,
        params: Mapping[str, Any] | None,
        *,
        headers: Mapping[str, str] | None = None,
        accept: frozenset[int] = frozenset({200}),
    ) -> httpx.Response:
        last_status: int | None = None
        for attempt in range(self._max_retries + 1):
            if self._limiter is not None:
                await self._limiter.acquire()
            try:
                response = await self._http.get(path, params=params, headers=headers)
            except httpx.TransportError as exc:
                if attempt == self._max_retries:
                    raise CompaniesHouseError(f"Network error calling {path}: {exc}") from exc
                await self._sleep(self._backoff(attempt, None))
                continue

            status = response.status_code
            if status in accept:
                return response
            if status in (401, 403):
                raise AuthError(f"{status} from Companies House for {path}", status)
            if status == 404:
                raise NotFoundError(f"Not found: {path}", status)
            if status == 406:
                raise NotAcceptableError(f"Format not available: {path}", status)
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
