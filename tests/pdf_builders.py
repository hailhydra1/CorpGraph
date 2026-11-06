"""Synthetic PDFs for tests, built on the fly so no binary (and no real filing) is committed.

A page is a list of text lines. `scan=True` turns it into what a scanned filing looks like: the
text is drawn, rendered to a bitmap, and only the bitmap is placed on the page, so the page has
no text layer at all.
"""

import io
from pathlib import Path

import pypdfium2 as pdfium
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

TOP = 780


def _draw_lines(c: canvas.Canvas, lines: list[str], size: tuple[float, float]) -> None:
    c.setFont("Helvetica", 11)
    y = size[1] - 60
    for line in lines:
        c.drawString(72, y, line)
        y -= 20


def _as_image(lines: list[str], size: tuple[float, float]) -> ImageReader:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=size)
    _draw_lines(c, lines, size)
    c.save()
    document = pdfium.PdfDocument(buf.getvalue())
    try:
        return ImageReader(document[0].render(scale=1.5).to_pil())
    finally:
        document.close()


def build_pdf(
    path: Path,
    pages: list[list[str]],
    *,
    scan: set[int] | None = None,
    outline: list[tuple[str, int, int]] | None = None,
    landscape_pages: set[int] | None = None,
) -> Path:
    """Write a PDF. `scan` and `landscape_pages` hold 1-based page numbers; `outline` is
    (title, page, level) with level 0 for top level."""
    scan = scan or set()
    landscape_pages = landscape_pages or set()
    c = canvas.Canvas(str(path), pagesize=A4)
    for number, lines in enumerate(pages, start=1):
        size = landscape(A4) if number in landscape_pages else A4
        c.setPageSize(size)
        if number in scan:
            c.drawImage(_as_image(lines, size), 0, 0, width=size[0], height=size[1])
        else:
            _draw_lines(c, lines, size)
        # reportlab keys an outline entry by its bookmark name, so each entry needs its own.
        for i, (_, page, _) in enumerate(outline or []):
            if page == number:
                c.bookmarkPage(f"o{i}")
        c.showPage()
    for i, (title, _, level) in enumerate(outline or []):
        c.addOutlineEntry(title, f"o{i}", level=level)
    c.save()
    return path


CONTENTS = [
    "CONTENTS",
    "Company information 1",
    "Strategic report 2",
    "Directors' report 3 - 4",
    "Balance sheet ........ 6",
    "Notes to the financial statements 7 - 14",
]

# What a company's accounts pages look like, enough for the inventory to see text.
COVER = [
    "ACME TRADING LIMITED",
    "Annual report and financial statements",
    "for the year ended 31 December 2012",
]
BALANCE = ["Balance sheet", "Fixed assets 12,345", "Cash at bank 1,234", "Net assets 13,579"]
NOTES = ["Notes to the financial statements", "Ultimate parent undertaking: Acme Holdings plc"]
