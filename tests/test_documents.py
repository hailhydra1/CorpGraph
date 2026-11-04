import asyncio
import json
import re
from pathlib import Path

import httpx
import pytest
from test_filings import FIXTURES, FixtureCH

from corpgraph.ch import (
    CompaniesHouseClient,
    CompaniesHouseError,
    NotAcceptableError,
    NotFoundError,
)
from corpgraph.filings import (
    DocumentStore,
    FormatUnavailableError,
    NoDocumentError,
    fetch_document_info,
    fetch_filing_document,
)

DOC_HOST = "document-api.company-information.service.gov.uk"
# Recorded: company 13391258's accounts (PDF + iXBRL), SC241685's 2015 accounts (PDF only), and
# Tesco PLC's 2026 accounts (a 236-page PDF); plus an annotation entry that has no document.
BOTH_DOC = "TXm3HjKHki5R_R7Pee5zLDxhIZM2MbQeHXFSGGMxhkU"
BOTH_TX = "MzM0OTgxMTgwNWFkaXF6a2N4"
PDF_ONLY_DOC = "7BPqoiBq1mNJVwpxeX_oGZD86GSvINSJUpVKMwbZmgA"
PDF_ONLY_TX = "MzExNzIzNjcyOGFkaXF6a2N4"
BIG_DOC = "-uIFIZvVQM2_WxuNYmjA10Fv96C0Yuxb-wNWhAqNezY"
NO_DOC_TX = "MzQ4Mzk3Njg2MGFkaXF6a2N4"

PDF_BYTES = b"%PDF-1.4\n" + b"x" * 5000
XHTML_BYTES = b'<?xml version="1.0"?><html xmlns:ix="http://www.xbrl.org/2013/inlineXBRL"/>'


async def no_sleep(_: float) -> None:
    """Backoff without the waiting."""


def make_client(handler, **kwargs) -> CompaniesHouseClient:
    return CompaniesHouseClient(
        "test-key",
        "https://ch.test",
        transport=httpx.MockTransport(handler),
        sleep=no_sleep,
        **kwargs,
    )


class ChunkedBody(httpx.AsyncByteStream):
    """A response body that is really streamed, in pieces, like a download from storage."""

    def __init__(self, body: bytes, chunk: int = 1000) -> None:
        self._body = body
        self._chunk = chunk

    async def __aiter__(self):
        for i in range(0, len(self._body), self._chunk):
            yield self._body[i : i + self._chunk]


class DocumentsCH:
    """A fake Companies House: recorded JSON for the public data API and the Document API
    metadata, and the Document API's real download dance (302 to a storage host, 406 for a format
    the document does not have, 404 for an unknown id)."""

    def __init__(self, storage_failures: list[int] | None = None, truncate_first: bool = False):
        self.public = FixtureCH()
        self.content_requests: list[dict[str, str]] = []
        self.storage_requests: list[httpx.Request] = []
        self.doc_api_auth: list[str | None] = []
        self._storage_failures = list(storage_failures or [])
        self._truncate_first = truncate_first

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == DOC_HOST:
            self.doc_api_auth.append(request.headers.get("Authorization"))
            return self._document_api(request)
        if request.url.host == "storage.test":
            return self._storage(request)
        return self.public(request)

    def _metadata(self, document_id: str) -> dict | None:
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", f"https://{DOC_HOST}/document/{document_id}")
        path = FIXTURES / f"{name}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def _document_api(self, request: httpx.Request) -> httpx.Response:
        document_id, _, tail = request.url.path.removeprefix("/document/").partition("/")
        meta = self._metadata(document_id)
        if meta is None:
            return httpx.Response(404, json={"error": "Invalid document ID"})
        if tail != "content":
            return httpx.Response(200, json=meta)
        accept = request.headers.get("Accept", "")
        self.content_requests.append({"id": document_id, "accept": accept})
        if accept not in meta["resources"]:
            return httpx.Response(406, json={"error": "Invalid document resource"})
        kind = "pdf" if accept == "application/pdf" else "xhtml"
        return httpx.Response(
            302,
            headers={"Location": f"https://storage.test/{document_id}/{kind}?X-Amz-Signature=s"},
        )

    def _storage(self, request: httpx.Request) -> httpx.Response:
        self.storage_requests.append(request)
        if self._storage_failures:
            return httpx.Response(self._storage_failures.pop(0))
        body = PDF_BYTES if request.url.path.endswith("/pdf") else XHTML_BYTES
        if self._truncate_first:
            self._truncate_first = False
            return httpx.Response(
                200, stream=ChunkedBody(body[:100]), headers={"Content-Length": str(len(body))}
            )
        return httpx.Response(
            200, stream=ChunkedBody(body), headers={"Content-Length": str(len(body))}
        )


# --- Document API metadata ---------------------------------------------------------------------


async def test_metadata_lists_formats_and_says_whether_ixbrl_exists():
    async with make_client(DocumentsCH()) as client:
        both = await fetch_document_info(client, BOTH_DOC)
        pdf_only = await fetch_document_info(client, PDF_ONLY_DOC)

    assert [(f.content_type, f.content_length) for f in both.formats] == [
        ("application/pdf", 20844),
        ("application/xhtml+xml", 17834),
    ]
    assert (both.has_pdf, both.has_ixbrl) == (True, True)
    assert (both.company_number, both.category, both.pages) == ("13391258", "accounts", 2)
    assert both.significant_date == "2022-05-31T00:00:00Z"
    assert (pdf_only.has_pdf, pdf_only.has_ixbrl) == (True, False)


async def test_a_large_listed_company_filing_is_pdf_only_and_its_size_is_known_up_front():
    async with make_client(DocumentsCH()) as client:
        info = await fetch_document_info(client, BIG_DOC)

    assert info.has_ixbrl is False
    assert info.pages == 236
    assert info.formats[0].content_length == 14316485


async def test_unknown_document_is_not_found():
    async with make_client(DocumentsCH()) as client:
        with pytest.raises(NotFoundError):
            await fetch_document_info(client, "doesnotexist123")


async def test_has_flags_are_part_of_the_serialised_metadata():
    async with make_client(DocumentsCH()) as client:
        body = (await fetch_document_info(client, BOTH_DOC)).model_dump()

    assert body["has_pdf"] is True
    assert body["has_ixbrl"] is True


# --- filing -> document ------------------------------------------------------------------------


async def test_a_filing_is_resolved_to_its_document_metadata():
    async with make_client(DocumentsCH()) as client:
        found = await fetch_filing_document(client, "13391258", BOTH_TX)

    assert found.filing.transaction_id == BOTH_TX
    assert found.filing.made_up_date == "2022-05-31"
    assert found.document.document_id == BOTH_DOC
    assert found.document.has_ixbrl is True


async def test_an_annotation_entry_has_no_document():
    async with make_client(DocumentsCH()) as client:
        with pytest.raises(NoDocumentError):
            await fetch_filing_document(client, "00445790", NO_DOC_TX)


async def test_a_filing_of_another_company_is_not_found():
    async with make_client(DocumentsCH()) as client:
        with pytest.raises(NotFoundError):
            await fetch_filing_document(client, "00445790", BOTH_TX)


async def test_a_transaction_id_that_could_escape_the_path_is_refused_before_any_request():
    ch = DocumentsCH()
    async with make_client(ch) as client:
        for bad in ("../../psc", "a/b", "", "x" * 65, "a b"):
            with pytest.raises(ValueError):
                await fetch_filing_document(client, "13391258", bad)

    assert ch.public.requests == []


# --- downloading -------------------------------------------------------------------------------


async def test_download_follows_the_redirect_without_sending_our_credentials_to_storage(tmp_path):
    ch = DocumentsCH()
    dest = tmp_path / "out.pdf"
    async with make_client(ch) as client:
        size = await client.download_document(BOTH_DOC, "application/pdf", dest)

    assert size == len(PDF_BYTES)
    assert dest.read_bytes() == PDF_BYTES
    assert ch.content_requests == [{"id": BOTH_DOC, "accept": "application/pdf"}]
    # The Document API got the key; the storage host (where S3 would reject it) did not.
    assert ch.doc_api_auth[-1] is not None and ch.doc_api_auth[-1].startswith("Basic ")
    assert [r.headers.get("Authorization") for r in ch.storage_requests] == [None]
    assert list(tmp_path.iterdir()) == [dest]


async def test_the_xhtml_rendition_is_requested_by_accept_header(tmp_path):
    ch = DocumentsCH()
    dest = tmp_path / "out.xhtml"
    async with make_client(ch) as client:
        await client.download_document(BOTH_DOC, "application/xhtml+xml", dest)

    assert ch.content_requests[0]["accept"] == "application/xhtml+xml"
    assert dest.read_bytes() == XHTML_BYTES


async def test_a_format_the_document_lacks_is_a_not_acceptable_error_and_leaves_no_file(tmp_path):
    dest = tmp_path / "out.xhtml"
    async with make_client(DocumentsCH()) as client:
        with pytest.raises(NotAcceptableError):
            await client.download_document(PDF_ONLY_DOC, "application/xhtml+xml", dest)

    assert list(tmp_path.iterdir()) == []


async def test_download_of_an_unknown_document_is_not_found(tmp_path):
    async with make_client(DocumentsCH()) as client:
        with pytest.raises(NotFoundError):
            await client.download_document("doesnotexist123", "application/pdf", tmp_path / "x")


async def test_a_storage_error_is_retried_and_then_succeeds(tmp_path):
    ch = DocumentsCH(storage_failures=[503])
    dest = tmp_path / "out.pdf"
    async with make_client(ch) as client:
        await client.download_document(BOTH_DOC, "application/pdf", dest)

    assert dest.read_bytes() == PDF_BYTES
    assert len(ch.storage_requests) == 2


async def test_a_truncated_download_is_retried_not_kept(tmp_path):
    ch = DocumentsCH(truncate_first=True)
    dest = tmp_path / "out.pdf"
    async with make_client(ch) as client:
        await client.download_document(BOTH_DOC, "application/pdf", dest)

    assert dest.read_bytes() == PDF_BYTES
    assert len(ch.storage_requests) == 2
    assert list(tmp_path.iterdir()) == [dest]


async def test_download_gives_up_after_the_retries_and_leaves_nothing_behind(tmp_path):
    ch = DocumentsCH(storage_failures=[500] * 10)
    async with make_client(ch, max_retries=2) as client:
        with pytest.raises(CompaniesHouseError):
            await client.download_document(BOTH_DOC, "application/pdf", tmp_path / "out.pdf")

    assert len(ch.storage_requests) == 3
    assert list(tmp_path.iterdir()) == []


async def test_a_storage_refusal_is_not_retried(tmp_path):
    # e.g. an expired link: 403 will not get better by asking again.
    ch = DocumentsCH(storage_failures=[403])
    async with make_client(ch) as client:
        with pytest.raises(CompaniesHouseError):
            await client.download_document(BOTH_DOC, "application/pdf", tmp_path / "out.pdf")

    assert len(ch.storage_requests) == 1


async def test_only_the_document_api_call_counts_against_the_rate_limit(tmp_path):
    class CountingLimiter:
        calls = 0

        async def acquire(self) -> None:
            self.calls += 1

    limiter = CountingLimiter()
    async with make_client(DocumentsCH(), limiter=limiter) as client:
        await client.download_document(BOTH_DOC, "application/pdf", tmp_path / "out.pdf")

    assert limiter.calls == 1


# --- the on-disk store -------------------------------------------------------------------------


async def test_a_document_is_downloaded_once_and_then_served_from_disk(tmp_path):
    ch = DocumentsCH()
    store = DocumentStore(tmp_path)
    async with make_client(ch) as client:
        info = await fetch_document_info(client, BOTH_DOC)
        first = await store.get(client, info, "pdf")
        second = await store.get(client, info, "pdf")

    assert first == second
    assert first.read_bytes() == PDF_BYTES
    assert len(ch.content_requests) == 1
    assert store.is_cached(BOTH_DOC, "application/pdf")
    assert not store.is_cached(BOTH_DOC, "application/xhtml+xml")


async def test_the_cache_survives_a_new_store_object(tmp_path):
    ch = DocumentsCH()
    async with make_client(ch) as client:
        info = await fetch_document_info(client, BOTH_DOC)
        await DocumentStore(tmp_path).get(client, info, "pdf")
        await DocumentStore(tmp_path).get(client, info, "pdf")

    assert len(ch.content_requests) == 1


async def test_each_format_is_cached_separately(tmp_path):
    store = DocumentStore(tmp_path)
    async with make_client(DocumentsCH()) as client:
        info = await fetch_document_info(client, BOTH_DOC)
        pdf = await store.get(client, info, "pdf")
        xhtml = await store.get(client, info, "xhtml")

    assert pdf != xhtml
    assert (pdf.suffix, xhtml.suffix) == (".pdf", ".xhtml")
    assert xhtml.read_bytes() == XHTML_BYTES


async def test_simultaneous_requests_for_one_document_download_it_once(tmp_path):
    ch = DocumentsCH()
    store = DocumentStore(tmp_path)
    async with make_client(ch) as client:
        info = await fetch_document_info(client, BOTH_DOC)
        paths = await asyncio.gather(*(store.get(client, info, "pdf") for _ in range(4)))

    assert len(set(paths)) == 1
    assert len(ch.content_requests) == 1


async def test_asking_for_a_missing_format_names_the_ones_there_without_calling_out(tmp_path):
    ch = DocumentsCH()
    store = DocumentStore(tmp_path)
    async with make_client(ch) as client:
        info = await fetch_document_info(client, PDF_ONLY_DOC)
        with pytest.raises(FormatUnavailableError) as caught:
            await store.get(client, info, "xhtml")

    assert caught.value.available == ["pdf"]
    assert "available: pdf" in str(caught.value)
    assert ch.content_requests == []


def test_ids_that_differ_only_in_case_get_different_files(tmp_path):
    # Document ids are case-sensitive base64; Windows file names are not.
    store = DocumentStore(tmp_path)

    lower = store.path_for("abcDEF", "application/pdf")
    upper = store.path_for("ABCdef", "application/pdf")

    assert lower != upper
    assert lower.name.lower() != upper.name.lower()
    assert lower.parent == Path(tmp_path)
