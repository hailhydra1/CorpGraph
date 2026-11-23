import os
import threading
from pathlib import Path

import pypdfium2 as pdfium
import pytest

from corpgraph.jobs import JobFailedError, JobQueue
from corpgraph.models.extract import ExtractedPage, ExtractedTable
from corpgraph.qa.cancel import Cancelled
from corpgraph.qa.extract import (
    PageStore,
    extract_pages,
    file_document_id,
    split_pdf,
    submit_extraction,
)
from tests.pdf_builders import build_pdf


class FakeExtractor:
    """Reads the text layer of the file it is given, one page each, and remembers every call."""

    def __init__(self, name: str = "fake-1", *, drop: set[int] | None = None) -> None:
        self.name = name
        self.calls: list[list[str]] = []
        self._drop = drop or set()

    def extract(self, pdf_path: Path) -> list[ExtractedPage]:
        document = pdfium.PdfDocument(str(pdf_path))
        pages = []
        try:
            texts = []
            for index in range(len(document)):
                textpage = document[index].get_textpage()
                texts.append(textpage.get_text_range())
                textpage.close()
        finally:
            document.close()
        self.calls.append(texts)
        for number, text in enumerate(texts, start=1):
            if number in self._drop:
                continue
            pages.append(
                ExtractedPage(
                    page=number,
                    markdown=text,
                    tables=[ExtractedTable(markdown="|a|", rows=[["a"]])],
                )
            )
        return pages


@pytest.fixture
def pdf(tmp_path) -> Path:
    # Page n says "Page n of the accounts", so content shows which original page it came from.
    return build_pdf(
        tmp_path / "accounts.pdf", [[f"Page {n} of the accounts"] for n in range(1, 11)]
    )


@pytest.fixture
def store() -> PageStore:
    return PageStore()


def test_split_pdf_keeps_only_the_pages_asked_for_in_the_order_given(pdf, tmp_path):
    out = split_pdf(pdf, [7, 2, 9], tmp_path / "part.pdf")

    document = pdfium.PdfDocument(str(out))
    texts = []
    for index in range(len(document)):
        textpage = document[index].get_textpage()
        texts.append(textpage.get_text_range())
        textpage.close()
    document.close()
    assert [t.strip() for t in texts] == [
        "Page 7 of the accounts",
        "Page 2 of the accounts",
        "Page 9 of the accounts",
    ]


def test_extracts_the_requested_pages_under_their_original_numbers(pdf, store):
    extractor = FakeExtractor()

    result = extract_pages(pdf, "doc-1", [8, 3], extractor=extractor, store=store)

    assert [p.page for p in result.pages] == [3, 8]
    assert "Page 3 of the accounts" in result.page(3).markdown
    assert "Page 8 of the accounts" in result.page(8).markdown
    assert result.converted_pages == [3, 8]
    assert result.cached_pages == []
    assert result.missing_pages == []
    # The extractor saw a 2-page file, not the 10-page one.
    assert [len(call) for call in extractor.calls] == [2]
    assert result.requested == [3, 8]
    assert result.extractor == "fake-1"
    assert result.page(3).tables[0].rows == [["a"]]


def test_a_second_request_for_the_same_pages_reads_nothing(pdf, store):
    extractor = FakeExtractor()
    first = extract_pages(pdf, "doc-1", [3, 4], extractor=extractor, store=store)

    second = extract_pages(pdf, "doc-1", [4, 3], extractor=extractor, store=store)

    assert len(extractor.calls) == 1
    assert second.cached_pages == [3, 4]
    assert second.converted_pages == []
    assert second.convert_seconds == 0
    assert second.pages == first.pages


def test_only_pages_not_yet_cached_are_converted(pdf, store):
    extractor = FakeExtractor()
    extract_pages(pdf, "doc-1", [3, 4], extractor=extractor, store=store)

    result = extract_pages(pdf, "doc-1", [4, 5, 6], extractor=extractor, store=store)

    assert result.cached_pages == [4]
    assert result.converted_pages == [5, 6]
    assert len(extractor.calls[1]) == 2
    assert "Page 5 of the accounts" in extractor.calls[1][0]
    assert [p.page for p in result.pages] == [4, 5, 6]


def test_the_cache_is_per_document(pdf, store):
    extractor = FakeExtractor()
    extract_pages(pdf, "doc-1", [3], extractor=extractor, store=store)

    result = extract_pages(pdf, "doc-2", [3], extractor=extractor, store=store)

    assert result.cached_pages == []
    assert len(extractor.calls) == 2


def test_a_different_extractor_does_not_reuse_the_pages_and_replaces_them(pdf, store):
    old, new = FakeExtractor("fake-1"), FakeExtractor("fake-2")
    extract_pages(pdf, "doc-1", [3], extractor=old, store=store)

    result = extract_pages(pdf, "doc-1", [3], extractor=new, store=store)

    assert result.converted_pages == [3]
    assert store.count("doc-1") == 1  # replaced, not added
    assert extract_pages(pdf, "doc-1", [3], extractor=new, store=store).cached_pages == [3]
    assert extract_pages(pdf, "doc-1", [3], extractor=old, store=store).converted_pages == [3]


def test_pages_are_converted_in_chunks_and_progress_is_reported(pdf, store):
    extractor = FakeExtractor()
    events = []

    result = extract_pages(
        pdf,
        "doc-1",
        [1, 2, 3, 4, 5],
        extractor=extractor,
        store=store,
        chunk_pages=2,
        progress=lambda stage, message, done, total: events.append((stage, done, total)),
    )

    assert [len(call) for call in extractor.calls] == [2, 2, 1]
    assert result.converted_pages == [1, 2, 3, 4, 5]
    converts = [(done, total) for stage, done, total in events if stage == "convert"]
    assert converts[-1] == (5, 5)
    assert [d for d, _ in converts] == sorted(d for d, _ in converts)  # never goes backwards
    assert {t for _, t in converts} == {5}
    assert events[0][0] == "cache"


def test_a_chunk_is_cached_as_soon_as_it_is_read(pdf, store):
    class FailsOnSecondChunk(FakeExtractor):
        def extract(self, pdf_path):
            if self.calls:
                raise RuntimeError("out of memory")
            return super().extract(pdf_path)

    with pytest.raises(RuntimeError):
        extract_pages(
            pdf, "doc-1", [1, 2, 3, 4], extractor=FailsOnSecondChunk(), store=store, chunk_pages=2
        )

    assert store.count("doc-1") == 2  # the first chunk survived
    retry = extract_pages(pdf, "doc-1", [1, 2, 3, 4], extractor=FakeExtractor(), store=store)
    assert retry.cached_pages == [1, 2]
    assert retry.converted_pages == [3, 4]


def test_a_cancelled_extraction_stops_between_chunks_and_keeps_what_it_read(pdf, store):
    cancel = threading.Event()

    class CancelsAfterFirstChunk(FakeExtractor):
        def extract(self, pdf_path):
            pages = super().extract(pdf_path)
            cancel.set()
            return pages

    extractor = CancelsAfterFirstChunk()
    with pytest.raises(Cancelled):
        extract_pages(
            pdf,
            "doc-1",
            [1, 2, 3, 4, 5, 6],
            extractor=extractor,
            store=store,
            chunk_pages=2,
            cancel=cancel,
        )
    assert len(extractor.calls) == 1  # the second chunk never started
    assert store.count("doc-1") == 2  # the first stays cached for the next question


def test_pages_the_extractor_returns_nothing_for_are_missing_and_not_cached(pdf, store):
    extractor = FakeExtractor(drop={2})  # the 2nd page of the sub-PDF, original page 6

    result = extract_pages(pdf, "doc-1", [5, 6, 7], extractor=extractor, store=store)

    assert result.missing_pages == [6]
    assert [p.page for p in result.pages] == [5, 7]
    assert store.count("doc-1") == 2
    assert extract_pages(
        pdf, "doc-1", [6], extractor=FakeExtractor(), store=store
    ).converted_pages == [6]


def test_pages_outside_the_document_are_dropped_with_a_note(pdf, store):
    extractor = FakeExtractor()

    result = extract_pages(pdf, "doc-1", [0, 3, 11, 99], extractor=extractor, store=store)

    assert result.requested == [3]
    assert [p.page for p in result.pages] == [3]
    assert "0, 11, 99" in result.notes[0]
    assert "10-page" in result.notes[0]


def test_no_pages_means_no_extractor_call(pdf, store):
    extractor = FakeExtractor()

    result = extract_pages(pdf, "doc-1", [], extractor=extractor, store=store)

    assert result.pages == []
    assert extractor.calls == []


def test_a_page_cap_keeps_the_first_pages_and_says_so(pdf, store):
    extractor = FakeExtractor()

    result = extract_pages(
        pdf, "doc-1", list(range(1, 11)), extractor=extractor, store=store, max_pages=4
    )

    assert [p.page for p in result.pages] == [1, 2, 3, 4]
    assert "first 4 of 10" in result.notes[0]


def test_the_cache_survives_a_restart(pdf, tmp_path):
    path = tmp_path / "cache" / "pages.sqlite"
    first = PageStore(path)
    extract_pages(pdf, "doc-1", [3, 4], extractor=FakeExtractor(), store=first)
    first.close()

    reopened = PageStore(path)
    extractor = FakeExtractor()
    result = extract_pages(pdf, "doc-1", [3, 4], extractor=extractor, store=reopened)

    assert extractor.calls == []
    assert result.cached_pages == [3, 4]
    reopened.close()


def test_file_document_id_depends_on_content_only(tmp_path):
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    a.write_bytes(b"one")
    b.write_bytes(b"one")
    assert file_document_id(a) == file_document_id(b)
    b.write_bytes(b"two")
    assert file_document_id(a) != file_document_id(b)
    assert file_document_id(a).startswith("sha256:")


async def test_submitted_extraction_streams_progress_and_returns_the_result(pdf, store):
    queue = JobQueue()
    extractor = FakeExtractor()

    job = submit_extraction(
        queue, pdf, "doc-1", [2, 3, 4], extractor=extractor, store=store, chunk_pages=2
    )
    events = [e async for e in job.stream()]
    await queue.close()

    kinds = [e.kind for e in events]
    assert kinds[0] == "queued" and kinds[1] == "started" and kinds[-1] == "done"
    assert any(e.stage == "convert" and (e.done, e.total) == (3, 3) for e in events)
    assert [p.page for p in job.result.pages] == [2, 3, 4]


async def test_the_same_extraction_submitted_twice_shares_one_job(pdf, store):
    queue = JobQueue()
    extractor = FakeExtractor()

    a = submit_extraction(queue, pdf, "doc-1", [2, 3], extractor=extractor, store=store)
    b = submit_extraction(queue, pdf, "doc-1", [3, 2], extractor=extractor, store=store)
    other = submit_extraction(queue, pdf, "doc-1", [2], extractor=extractor, store=store)
    await a.wait()
    await other.wait()
    await queue.close()

    assert a is b
    assert other is not a


async def test_a_failing_extractor_fails_the_job_with_its_message(pdf, store):
    class Broken(FakeExtractor):
        def extract(self, pdf_path):
            raise RuntimeError("layout model not found")

    queue = JobQueue()
    job = submit_extraction(queue, pdf, "doc-1", [2], extractor=Broken(), store=store)
    with pytest.raises(JobFailedError, match="layout model not found"):
        await job.wait()
    await queue.close()


@pytest.mark.skipif(
    os.environ.get("CORPGRAPH_RUN_DOCLING_TESTS") != "1",
    reason="runs the real Docling models (downloaded on first use, ~1 minute); "
    "set CORPGRAPH_RUN_DOCLING_TESTS=1",
)
def test_real_docling_reads_a_scanned_page_and_maps_it_to_the_original_number(tmp_path):
    from corpgraph.qa.extract import DoclingExtractor

    pdf = build_pdf(
        tmp_path / "scan.pdf",
        [
            ["Directors' report"],
            ["21. Ultimate parent undertaking", "The ultimate parent is Acme Holdings plc."],
            ["Strategic report"],
        ],
        scan={1, 2, 3},
    )

    result = extract_pages(pdf, "real-1", [2], extractor=DoclingExtractor(), store=PageStore())

    assert result.converted_pages == [2]
    text = " ".join(result.page(2).markdown.lower().split())
    assert "ultimate parent" in text
    assert "acme holdings" in text
