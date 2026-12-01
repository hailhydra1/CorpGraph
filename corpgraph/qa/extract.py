"""Selective extraction: run Docling on the pages triage picked, not on the whole filing.

Docling (layout, tables, OCR) reads a page in seconds on a CPU, so a 236-page scanned annual report
costs tens of minutes. Triage (triage.py) says which handful of pages can hold the answer; this
module

  1. looks each page up in a permanent cache keyed by (document id, page),
  2. copies the pages that are not cached into a small sub-PDF (in chunks of `chunk_pages`),
  3. runs the extractor on the sub-PDF and maps its pages back to the original page numbers,
  4. caches what came out and returns the content of every requested page.

A filing never changes once filed, so a cached page is never recomputed; a different extractor
(name or version) does not reuse another one's pages, it replaces them.

The extractor sits behind `PageExtractor` so tests run offline with a fake; `DoclingExtractor` is
the real one. Work is synchronous and CPU-bound: call `extract_pages` from a worker thread, or
use `submit_extraction`, which runs it on the job queue and reports progress events.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import sqlite3
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import pypdfium2 as pdfium

from corpgraph.jobs import Job, JobQueue, Progress
from corpgraph.models.extract import ExtractedPage, ExtractedTable, ExtractionResult
from corpgraph.qa.cancel import check
from corpgraph.tracing import traced_step

log = logging.getLogger(__name__)

DEFAULT_CHUNK_PAGES = 12
# A question never needs more than this many pages extracted; the rest is dropped with a note
# (10.1 will make it a setting).
MAX_PAGES = 30

ProgressFn = Callable[[str, str, int | None, int | None], None]


class PageExtractor(Protocol):
    """Reads a (sub-)PDF. `name` identifies the extractor and its version in the cache."""

    name: str

    def extract(self, pdf_path: Path) -> list[ExtractedPage]:
        """One ExtractedPage per page of the file, numbered 1..n as in that file."""
        ...


# --- Docling ------------------------------------------------------------------------------------


class DoclingExtractor:
    """Docling with layout analysis, table structure and OCR for pages that are images.

    The converter is built once and shared (building it loads the models; the first conversion
    also downloads them from Hugging Face if they are not on the machine yet, a few hundred MB).
    Conversions are serialised by a lock: Docling already uses all cores for one conversion.
    """

    def __init__(self, *, ocr: bool = True, table_structure: bool = True) -> None:
        from importlib.metadata import version

        self._ocr = ocr
        self._tables = table_structure
        self.name = (
            f"docling-{version('docling')}"
            f"+ocr={'on' if ocr else 'off'}+tables={'on' if table_structure else 'off'}"
        )
        self._converter = None
        self._lock = threading.Lock()

    def _build(self):  # type: ignore[no-untyped-def]
        # The warning is about symlinks on Windows without developer mode; caching still works.
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        options = PdfPipelineOptions(do_ocr=self._ocr, do_table_structure=self._tables)
        return DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
        )

    def warm_up(self) -> None:
        """Load the models now, so the first real conversion is not charged for it."""
        with self._lock:
            if self._converter is None:
                self._converter = self._build()
            from docling.datamodel.base_models import InputFormat

            self._converter.initialize_pipeline(InputFormat.PDF)

    def extract(self, pdf_path: Path) -> list[ExtractedPage]:
        with self._lock:
            if self._converter is None:
                self._converter = self._build()
            converted = self._converter.convert(str(pdf_path))
        document = converted.document
        tables: dict[int, list[ExtractedTable]] = {}
        for table in document.tables:
            if not table.prov:
                continue
            rows = [[cell.text for cell in row] for row in table.data.grid]
            tables.setdefault(table.prov[0].page_no, []).append(
                ExtractedTable(markdown=table.export_to_markdown(doc=document), rows=rows)
            )
        return [
            ExtractedPage(
                page=number,
                markdown=document.export_to_markdown(page_no=number).strip(),
                tables=tables.get(number, []),
            )
            for number in sorted(document.pages)
        ]


# --- cache --------------------------------------------------------------------------------------


class PageStore:
    """SQLite cache of extracted pages, one row per (document id, page), kept forever."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Extraction runs on worker threads, so one connection is shared behind a lock.
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS pages ("
                "document_id TEXT NOT NULL, page INTEGER NOT NULL, extractor TEXT NOT NULL, "
                "content TEXT NOT NULL, created_at REAL NOT NULL, "
                "PRIMARY KEY (document_id, page))"
            )
            self._db.commit()

    def get_many(
        self, document_id: str, pages: list[int], extractor: str
    ) -> dict[int, ExtractedPage]:
        """The cached pages among `pages` that this extractor produced."""
        if not pages:
            return {}
        marks = ",".join("?" * len(pages))
        with self._lock:
            rows = self._db.execute(
                f"SELECT page, content FROM pages WHERE document_id = ? AND extractor = ? "
                f"AND page IN ({marks})",
                (document_id, extractor, *pages),
            ).fetchall()
        return {page: ExtractedPage.model_validate_json(content) for page, content in rows}

    def put_many(self, document_id: str, extractor: str, pages: list[ExtractedPage]) -> None:
        with self._lock:
            self._db.executemany(
                "INSERT OR REPLACE INTO pages "
                "(document_id, page, extractor, content, created_at) VALUES (?, ?, ?, ?, ?)",
                [(document_id, p.page, extractor, p.model_dump_json(), time.time()) for p in pages],
            )
            self._db.commit()

    def count(self, document_id: str | None = None) -> int:
        with self._lock:
            if document_id is None:
                return self._db.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
            return self._db.execute(
                "SELECT COUNT(*) FROM pages WHERE document_id = ?", (document_id,)
            ).fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._db.close()


# --- splitting ----------------------------------------------------------------------------------


def split_pdf(source: str | Path, pages: list[int], target: str | Path) -> Path:
    """Write the 1-based `pages` of `source`, in the order given, as a new PDF at `target`."""
    document = pdfium.PdfDocument(str(source))
    try:
        part = pdfium.PdfDocument.new()
        try:
            part.import_pages(document, [p - 1 for p in pages])
            part.save(str(target))
        finally:
            part.close()
    finally:
        document.close()
    return Path(target)


def file_document_id(path: str | Path) -> str:
    """A document id for a PDF that did not come from Companies House: its content hash, so the
    same bytes always hit the same cache rows."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def _chunks(pages: list[int], size: int) -> list[list[int]]:
    return [pages[i : i + size] for i in range(0, len(pages), size)]


# --- extraction ---------------------------------------------------------------------------------


def _trace_inputs(inputs: dict) -> dict:
    return {"document_id": inputs["document_id"], "pages": inputs["pages"]}


def _trace_outputs(result: ExtractionResult) -> dict:
    # Which pages came from where and what it cost. The text itself shows up in the trace of the
    # answer step that reads it.
    return result.model_dump(mode="json", exclude={"pages"})


@traced_step("extract-pages", process_inputs=_trace_inputs, process_outputs=_trace_outputs)
def extract_pages(
    path: str | Path,
    document_id: str,
    pages: list[int],
    *,
    extractor: PageExtractor,
    store: PageStore,
    progress: ProgressFn | None = None,
    chunk_pages: int = DEFAULT_CHUNK_PAGES,
    max_pages: int = MAX_PAGES,
    cancel: threading.Event | None = None,
) -> ExtractionResult:
    """The content of `pages` (1-based, of the PDF at `path`), reading only what is not cached.
    Setting `cancel` stops it before the next chunk (raises `Cancelled`); chunks already read stay
    cached.

    `progress(stage, message, done, total)` is called as it goes (`total` is the number of
    pages to convert, so the caller can draw a bar). Blocking; run it off the event loop.
    """
    started = time.perf_counter()
    report: ProgressFn = progress or (lambda *_: None)
    result = ExtractionResult(document_id=document_id, extractor=extractor.name)

    document = pdfium.PdfDocument(str(path))
    try:
        page_count = len(document)
    finally:
        document.close()

    wanted = sorted(set(pages))
    outside = [p for p in wanted if not 1 <= p <= page_count]
    if outside:
        result.notes.append(
            f"Pages {', '.join(map(str, outside))} are outside the {page_count}-page document."
        )
    wanted = [p for p in wanted if 1 <= p <= page_count]
    if len(wanted) > max_pages:
        result.notes.append(f"Only the first {max_pages} of {len(wanted)} pages were extracted.")
        wanted = wanted[:max_pages]
    result.requested = wanted

    report("cache", f"Looking up {len(wanted)} pages", None, None)
    found = store.get_many(document_id, wanted, extractor.name)
    result.cached_pages = sorted(found)
    todo = [p for p in wanted if p not in found]
    report(
        "cache",
        f"{len(found)} pages cached, {len(todo)} to read",
        len(found),
        len(wanted),
    )

    done = 0
    for chunk in _chunks(todo, chunk_pages):
        check(cancel)
        with tempfile.TemporaryDirectory(prefix="corpgraph-") as tmp:
            report("split", f"Copying pages {_span(chunk)} to a sub-PDF", done, len(todo))
            part = split_pdf(path, chunk, Path(tmp) / "pages.pdf")
            report("convert", f"Reading pages {_span(chunk)}", done, len(todo))
            began = time.perf_counter()
            extracted = extractor.extract(part)
            result.convert_seconds += time.perf_counter() - began
        fresh = []
        by_position = {p.page: p for p in extracted}
        for position, original in enumerate(chunk, start=1):
            got = by_position.get(position)
            if got is None:
                result.missing_pages.append(original)
                continue
            fresh.append(got.model_copy(update={"page": original}))
        store.put_many(document_id, extractor.name, fresh)
        found.update({p.page: p for p in fresh})
        result.converted_pages.extend(p.page for p in fresh)
        done += len(chunk)
        report("convert", f"Read pages {_span(chunk)}", done, len(todo))

    result.pages = [found[p] for p in wanted if p in found]
    result.converted_pages.sort()
    result.missing_pages.sort()
    result.convert_seconds = round(result.convert_seconds, 3)
    result.seconds = round(time.perf_counter() - started, 3)
    log.info(
        "extracted %s: %d pages (%d cached, %d converted) in %.1fs, extractor %.1fs",
        document_id,
        len(result.pages),
        len(result.cached_pages),
        len(result.converted_pages),
        result.seconds,
        result.convert_seconds,
    )
    return result


def _span(pages: list[int]) -> str:
    return str(pages[0]) if len(pages) == 1 else f"{pages[0]}-{pages[-1]}"


def submit_extraction(
    queue: JobQueue,
    path: str | Path,
    document_id: str,
    pages: list[int],
    *,
    extractor: PageExtractor,
    store: PageStore,
    **options: int,
) -> Job[ExtractionResult]:
    """Queue an extraction. The same document and pages submitted again while the first is still
    queued or running share its job, so one filing is never read twice at once."""
    key = f"extract:{document_id}:{extractor.name}:{','.join(map(str, sorted(set(pages))))}"

    def work(progress: Progress) -> ExtractionResult:
        return extract_pages(
            path,
            document_id,
            pages,
            extractor=extractor,
            store=store,
            progress=progress,
            **options,
        )

    return queue.submit(work, key=key, label=f"Extract {len(set(pages))} pages")


# --- command line -------------------------------------------------------------------------------


def parse_pages(text: str) -> list[int]:
    """'3,5-7' -> [3, 5, 6, 7]."""
    pages: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        start, _, end = part.partition("-")
        low, high = int(start), int(end or start)
        if low < 1 or high < low:
            raise ValueError(f"bad page range: {part!r}")
        pages.update(range(low, high + 1))
    return sorted(pages)


def render_result(result: ExtractionResult, *, preview_chars: int = 400) -> str:
    lines = [
        f"Extractor {result.extractor}",
        f"Pages {', '.join(map(str, result.requested)) or '-'}: "
        f"{len(result.cached_pages)} from cache, {len(result.converted_pages)} converted"
        + (f", {len(result.missing_pages)} missing" if result.missing_pages else ""),
        f"Took {result.seconds:g}s, of which the extractor {result.convert_seconds:g}s",
    ]
    lines.extend(f"Note: {note}" for note in result.notes)
    for page in result.pages:
        text = " ".join(page.markdown.split())
        more = "..." if len(text) > preview_chars else ""
        lines.append(f"\n--- page {page.page} ({len(page.tables)} tables) ---")
        lines.append(text[:preview_chars] + more)
    return "\n".join(lines)


def main() -> None:
    from corpgraph.config import get_settings
    from corpgraph.models.qa import Period, QuestionPlan
    from corpgraph.qa.targets import target_for
    from corpgraph.qa.triage import triage_pdf

    parser = argparse.ArgumentParser(
        prog="python -m corpgraph.qa.extract",
        description="Extract chosen pages of a filing PDF with Docling, using the page cache. "
        "Pages come from --pages, or from page triage for --intent.",
    )
    parser.add_argument("pdf", nargs="?", help="path to a PDF file")
    parser.add_argument("--company", help="company number (with --filing, instead of a path)")
    parser.add_argument("--filing", help="filing transaction id; its PDF is downloaded and cached")
    parser.add_argument("--pages", help="pages to extract, e.g. 3,5-7")
    parser.add_argument(
        "--intent",
        choices=["ownership", "financial_figure", "officers", "status_event", "address"],
        help="let page triage choose the pages for this kind of question",
    )
    parser.add_argument("--metric", help="for financial_figure, e.g. turnover")
    parser.add_argument("--focus", choices=["ultimate_parent", "immediate_parent", "owners"])
    parser.add_argument("--chunk-pages", type=int, default=DEFAULT_CHUNK_PAGES)
    parser.add_argument(
        "--no-cache", action="store_true", help="use an empty cache and do not keep the result"
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="also run Docling over the whole PDF (slow: the baseline to compare timings with)",
    )
    parser.add_argument("--json", action="store_true", help="print as JSON")
    args = parser.parse_args()
    if bool(args.pdf) == bool(args.company or args.filing) or bool(args.company) != bool(
        args.filing
    ):
        parser.error("give either a PDF path, or both --company and --filing")
    if bool(args.pages) == bool(args.intent):
        parser.error("give either --pages or --intent")
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)

    if args.pdf:
        path = Path(args.pdf)
        document_id = file_document_id(path)
    else:
        from corpgraph.filings.inventory import download_pdf_with_id

        path, document_id = asyncio.run(download_pdf_with_id(args.company, args.filing))

    record: dict[str, object] = {"pdf": str(path), "document_id": document_id}
    if args.intent:
        plan = QuestionPlan(
            intent=args.intent,
            period=Period(kind="none", year=None, end_year=None, as_of=None),
            metric=args.metric,
            ownership_focus=args.focus,
            answerable_in_principle=True,
            unanswerable_reason=None,
        )
        target = target_for(plan)
        assert target is not None
        triage = triage_pdf(path, target)
        print(f"Triage chose pages {triage.pages} in {triage.seconds:g}s", file=sys.stderr)
        pages = triage.pages
        record["triage_seconds"] = triage.seconds
        record["triage_pages"] = triage.pages
        if not pages:
            print("Triage found no page to extract.", file=sys.stderr)
            sys.exit(1)
    else:
        pages = parse_pages(args.pages)

    extractor = DoclingExtractor()
    store = PageStore(
        ":memory:" if args.no_cache else Path(get_settings().cache_dir) / "pages.sqlite"
    )
    print("Loading Docling models ...", file=sys.stderr)
    extractor.warm_up()  # model load is a one-off cost, charged to neither timing below
    result = extract_pages(
        path,
        document_id,
        pages,
        extractor=extractor,
        store=store,
        chunk_pages=args.chunk_pages,
    )
    record["selective"] = result.model_dump(exclude={"pages"})
    page_count = len(pdfium.PdfDocument(str(path)))
    record["page_count"] = page_count

    if args.full:
        print(f"Running Docling over all {page_count} pages (this is slow) ...", file=sys.stderr)
        began = time.perf_counter()
        extractor.extract(path)
        full_seconds = round(time.perf_counter() - began, 3)
        record["full_seconds"] = full_seconds
        if result.converted_pages and full_seconds:
            record["selective_vs_full"] = round(result.convert_seconds / full_seconds, 4)
        print(
            f"Selective {result.convert_seconds:g}s on {len(result.converted_pages)} pages; "
            f"full {full_seconds:g}s on {page_count} pages",
            file=sys.stderr,
        )

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"extract-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(result.model_dump_json(indent=2) if args.json else render_result(result))
    print(f"\nTimings written to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
