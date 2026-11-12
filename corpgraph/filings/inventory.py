"""Page inventory of a PDF: what is on each page before anything expensive is done.

Everything here is cheap and local (no OCR, no network): the page triage strategies in 6.2 use
it to decide which pages can be read from the text layer, which must be OCR'd, and whether the
document tells us where its sections are (bookmarks or a printed contents page).
"""

import argparse
import asyncio
import re
import sys
from pathlib import Path

import pypdfium2 as pdfium

from corpgraph.models.inventory import (
    ContentsEntry,
    ContentsPage,
    OutlineEntry,
    PageInfo,
    PageInventory,
)

# A page needs at least this many non-blank characters to count as having a text layer. A scan
# can carry a few stray characters (a stamp, a page number); a real page has far more. A digital
# page with fewer is almost empty, so sending it to OCR instead costs little.
MIN_TEXT_CHARS = 20
# Companies House accounts put the contents on the first pages (after a cover, at most).
CONTENTS_SCAN_PAGES = 5
MIN_CONTENTS_ENTRIES = 3

_HEADING = re.compile(r"^(?:table of )?(?:contents|index)(?: page)?$", re.IGNORECASE)
# "Title ..... 12" or "Title   12 - 14". The page number must stand alone: not preceded by a
# digit, comma or dot, so "Cash at bank 1,234" is not an entry.
_ENTRY = re.compile(
    r"^(?P<title>.*?[A-Za-z].*?)[\s.·…_\-–]*\s(?P<start>\d{1,3})"
    r"(?:\s*(?:-|–|to)\s*(?P<end>\d{1,3}))?$"
)
_PAGE_ONLY = re.compile(r"^(?P<start>\d{1,3})(?:\s*(?:-|–|to)\s*(?P<end>\d{1,3}))?$")
_LEADERS = re.compile(r"[\s.·…_\-–]+$")


def inventory_pdf(
    path: str | Path,
    *,
    min_text_chars: int = MIN_TEXT_CHARS,
    contents_scan_pages: int = CONTENTS_SCAN_PAGES,
) -> PageInventory:
    """Inventory of a PDF on disk. Raises pdfium's PdfiumError if the file is not a readable PDF."""
    document = pdfium.PdfDocument(str(path))
    try:
        pages: list[PageInfo] = []
        page_texts: list[str] = []  # kept only for the pages a contents page may be on
        for index in range(len(document)):
            page = document[index]
            try:
                width, height = page.get_size()
                textpage = page.get_textpage()
                try:
                    text = textpage.get_text_range()
                finally:
                    textpage.close()
            finally:
                page.close()
            chars = sum(1 for ch in text if not ch.isspace())
            pages.append(
                PageInfo(
                    number=index + 1,
                    width=round(width, 1),
                    height=round(height, 1),
                    text_chars=chars,
                    has_text_layer=chars >= min_text_chars,
                )
            )
            if index < contents_scan_pages:
                page_texts.append(text)
        outline = _read_outline(document)
    finally:
        document.close()

    notes: list[str] = []
    if not outline:
        notes.append("The PDF has no bookmarks.")
    contents = None
    scanned_front = [p.number for p in pages[:contents_scan_pages] if not p.has_text_layer]
    for number, text in enumerate(page_texts, start=1):
        if pages[number - 1].has_text_layer:
            contents = parse_contents_page(number, text)
            if contents:
                break
    if contents is None:
        if scanned_front:
            notes.append(
                f"Pages {_ranges(scanned_front)} have no text layer, so a contents page in the "
                f"first {contents_scan_pages} pages can only be found by OCR."
            )
        else:
            notes.append("No contents page found in the first pages.")
    return PageInventory(
        page_count=len(pages), pages=pages, outline=outline, contents_page=contents, notes=notes
    )


def parse_contents_page(page: int, text: str) -> ContentsPage | None:
    """The contents page parsed from one page's text, or None if this page is not one.

    Needs a "Contents"/"Index" heading line and at least MIN_CONTENTS_ENTRIES entries whose page
    numbers do not go backwards. Without the heading a balance sheet (labels with numbers at the
    end of the line) would look like a contents page, so a contents page that is not headed is
    deliberately not detected.
    """
    lines = [line.strip() for line in text.splitlines()]
    heading = next((i for i, line in enumerate(lines) if _HEADING.match(line)), None)
    if heading is None:
        return None
    entries = _parse_entries(lines[heading + 1 :])
    if len(entries) < MIN_CONTENTS_ENTRIES:
        return None
    starts = [e.printed_page for e in entries]
    if any(later < earlier for earlier, later in zip(starts, starts[1:], strict=False)):
        return None
    return ContentsPage(page=page, entries=entries)


# --- contents pages read by OCR ---------------------------------------------------------------

_CONTENTS_WORD = re.compile(r"\bcontents\b", re.IGNORECASE)
# A word followed by a 1-3 digit number: the shape of a contents line, wherever it sits on a row.
_LABELLED_NUMBER = re.compile(r"[^\W\d_]\)?\s+(?P<n>\d{1,3})(?=\s|$)")
MIN_SCANNED_ENTRIES = 6
# Nothing is listed after the last entry, so its section runs to the end of the document (the
# caller clamps the end to the page count).
RUNS_TO_END = 9999


def parse_scanned_contents(page: int, text: str, titles: tuple[str, ...]) -> ContentsPage | None:
    """The entries for `titles` from a contents page that OCR read, or None if it is not one.

    OCR of a multi-column contents page puts one row of the page on one line, so the strict
    parser above (a bare "Contents" line, one entry per line, page numbers in order) finds
    nothing: a row reads "Contents 04 Group income statement 121", with the next column's entry
    joined on the end. So this does not try to read the layout. It accepts a page that says
    "contents" and has many "word number" fragments, then looks for each wanted title and takes
    the first number after it on the same row. Spaces inside a title are optional because OCR
    often drops them. Only the wanted titles come back. A section runs until the next larger
    page number printed anywhere on the page, which is right whichever column that entry is in
    (the income statement on 121 ends at 121 because the next entry starts on 122; the notes on
    127 run to 199 because the next one starts on 200).
    """
    if not _CONTENTS_WORD.search(text):
        return None
    listed = sorted({int(m.group("n")) for m in _LABELLED_NUMBER.finditer(text)})
    if len(listed) < MIN_SCANNED_ENTRIES:
        return None
    entries: list[ContentsEntry] = []
    seen: set[tuple[str, int]] = set()
    for title in titles:
        spaced = r"\s*".join(re.escape(ch) for ch in title if not ch.isspace())
        pattern = re.compile(
            rf"(?P<title>{spaced})[^\d\n]{{0,25}}?\s(?P<page>\d{{1,3}})(?=\s|$)", re.I
        )
        for line in text.splitlines():
            for match in pattern.finditer(line):
                printed = int(match.group("page"))
                if printed < 1 or (title, printed) in seen:
                    continue
                seen.add((title, printed))
                later = [n for n in listed if n > printed]
                entries.append(
                    ContentsEntry(
                        title=match.group("title"),
                        printed_page=printed,
                        printed_end_page=later[0] - 1 if later else RUNS_TO_END,
                    )
                )
    if not entries:
        return None
    return ContentsPage(page=page, entries=sorted(entries, key=lambda e: e.printed_page))


def _parse_entries(lines: list[str]) -> list[ContentsEntry]:
    """Entries from the lines under the heading. PDFs differ on whether the page number is on
    the title's line or on the next one, so a number-only line completes the title before it."""
    entries: list[ContentsEntry] = []
    pending: str | None = None
    for line in lines:
        if not line:
            continue
        if match := _ENTRY.match(line):
            entries.append(_entry(match.group("title"), match))
            pending = None
        elif (match := _PAGE_ONLY.match(line)) and pending:
            entries.append(_entry(pending, match))
            pending = None
        elif any(ch.isalpha() for ch in line):
            pending = line
    return entries


def _entry(title: str, match: re.Match[str]) -> ContentsEntry:
    end = match.group("end")
    return ContentsEntry(
        title=_LEADERS.sub("", title),
        printed_page=int(match.group("start")),
        printed_end_page=int(end) if end else None,
    )


def _read_outline(document: pdfium.PdfDocument) -> list[OutlineEntry]:
    outline = []
    for item in document.get_toc():
        dest = item.get_dest()
        index = dest.get_index() if dest is not None else None
        outline.append(
            OutlineEntry(
                title=item.get_title().strip(),
                level=item.level,
                page=None if index is None else index + 1,
            )
        )
    return outline


def _ranges(numbers: list[int]) -> str:
    """[1, 2, 3, 5] -> '1-3, 5'"""
    parts: list[str] = []
    start = prev = numbers[0]
    for n in [*numbers[1:], None]:
        if n is not None and n == prev + 1:
            prev = n
            continue
        parts.append(str(start) if start == prev else f"{start}-{prev}")
        if n is not None:
            start = prev = n
    return ", ".join(parts)


def render_inventory(inventory: PageInventory) -> str:
    sizes = sorted({(p.width, p.height) for p in inventory.pages})
    lines = [
        f"Pages: {inventory.page_count}"
        f"   page size: {', '.join(f'{w:g} x {h:g} pt' for w, h in sizes)}"
    ]
    text, image = inventory.text_pages, inventory.image_only_pages
    if inventory.is_scanned:
        lines.append("Text layer: none on any page (scanned: every page needs OCR)")
    else:
        lines.append(f"Text layer: {len(text)} pages ({_ranges(text) if text else '-'})")
        lines.append(f"Image only: {len(image)} pages ({_ranges(image) if image else '-'})")
    if inventory.outline:
        lines.append(f"Bookmarks: {len(inventory.outline)}")
        lines.extend(
            f"  {'  ' * o.level}{o.title}  ->  page {o.page if o.page else '?'}"
            for o in inventory.outline
        )
    if inventory.contents_page:
        lines.append(f"Contents page: PDF page {inventory.contents_page.page}")
        for e in inventory.contents_page.entries:
            end = f"-{e.printed_end_page}" if e.printed_end_page else ""
            lines.append(f"  {e.title}  ->  printed page {e.printed_page}{end}")
    lines.extend(f"Note: {note}" for note in inventory.notes)
    return "\n".join(lines)


async def download_pdf_with_id(company_number: str, transaction_id: str) -> tuple[Path, str]:
    """The cached PDF of a filing, downloaded first if needed, and its Document API id (the key
    the extraction cache uses)."""
    from corpgraph.ch import CompaniesHouseClient
    from corpgraph.config import get_settings
    from corpgraph.filings import DocumentStore, fetch_filing_document

    settings = get_settings()
    async with CompaniesHouseClient.from_settings(settings) as client:
        found = await fetch_filing_document(client, company_number, transaction_id)
        store = DocumentStore(Path(settings.cache_dir) / "documents")
        path = await store.get(client, found.document, "pdf")
        return path, found.document.document_id


async def download_pdf(company_number: str, transaction_id: str) -> Path:
    return (await download_pdf_with_id(company_number, transaction_id))[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m corpgraph.filings.inventory",
        description="Print the page inventory of a PDF: text layer per page, bookmarks, contents.",
    )
    parser.add_argument("pdf", nargs="?", help="path to a PDF file")
    parser.add_argument("--company", help="company number (with --filing, instead of a path)")
    parser.add_argument("--filing", help="filing transaction id; its PDF is downloaded and cached")
    parser.add_argument("--json", action="store_true", help="print as JSON")
    args = parser.parse_args()
    if bool(args.pdf) == bool(args.company or args.filing) or bool(args.company) != bool(
        args.filing
    ):
        parser.error("give either a PDF path, or both --company and --filing")
    sys.stdout.reconfigure(encoding="utf-8")
    path = Path(args.pdf) if args.pdf else asyncio.run(download_pdf(args.company, args.filing))
    try:
        inventory = inventory_pdf(path)
    except pdfium.PdfiumError as exc:
        print(f"Not a readable PDF: {exc}", file=sys.stderr)
        sys.exit(1)
    print(inventory.model_dump_json(indent=2) if args.json else render_inventory(inventory))


if __name__ == "__main__":
    main()
