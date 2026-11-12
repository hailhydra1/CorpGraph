"""Fast OCR for page triage: render a page small, read it, keep only the text.

This is not extraction. Triage only needs to know which page says "ultimate parent" or "profit
and loss account", so the page is rendered at a low resolution and read with RapidOCR (ONNX,
CPU, models bundled in the wheel, no network). Full layout and table extraction is Docling's job
(6.3), on the pages triage picks.

Measured on a real 236-page scanned annual report (CPU, one process): a page takes about 3 s at
72 dpi for plain text up to 17 s for a dense four-column page at 108 dpi, so reading every page
takes tens of minutes and running workers in parallel only gained about 30%. That is why the
strategies in triage.py bound how many pages they read. At 72 dpi (scale 1.0) dense small print
came out garbled (4 of 7 test phrases found); at 108 dpi (scale 1.5) all 7, and 144 dpi (2.0)
found no more, so OCR_SCALE is 1.5.
"""

import threading
from collections.abc import Sequence
from typing import Any, Protocol

import pypdfium2 as pdfium
from PIL import Image

OCR_SCALE = 1.5
# The page title is read from the top of the page only. Measured on a real scan (CPU): reading the
# top 35% takes about 0.4-1.9 s against 4.7-12.6 s for the whole page, and is enough to read a
# statement's title ("Group income statement"). The top 25% returned no text at all (the detector
# does not cope with a crop that wide and short), so do not shrink this without re-measuring.
HEADER_FRACTION = 0.35


class OcrEngine(Protocol):
    """Anything that reads a page image into text, one line of the page per line of text."""

    def read(self, image: Image.Image) -> str: ...


def render_page(document: pdfium.PdfDocument, page: int, scale: float = OCR_SCALE) -> Image.Image:
    """Page `page` (1-based) as an RGB image, `scale` times its size in points (72 dpi at 1.0)."""
    pdf_page = document[page - 1]
    try:
        return pdf_page.render(scale=scale).to_pil().convert("RGB")
    finally:
        pdf_page.close()


def crop_header(image: Image.Image) -> Image.Image:
    """The top HEADER_FRACTION of a page image, where its title is."""
    return image.crop((0, 0, image.width, max(1, int(image.height * HEADER_FRACTION))))


def lines_from_boxes(items: Sequence[Sequence[Any]]) -> str:
    """Text lines from OCR results shaped [box, text, score]: boxes that sit on the same row
    are joined left to right, rows top to bottom.

    OCR returns each fragment on its own, so "Balance sheet" and its page number "6" arrive as
    two boxes. Joining them is what lets a contents line be read as "title ... page". A page
    with several columns gives one row per line across all of them.
    """
    boxes = []
    for box, text, *_ in items:
        ys = [point[1] for point in box]
        xs = [point[0] for point in box]
        boxes.append((sum(ys) / len(ys), max(ys) - min(ys), min(xs), str(text)))
    if not boxes:
        return ""
    heights = sorted(height for _, height, _, _ in boxes)
    tolerance = max(heights[len(heights) // 2] * 0.5, 1.0)
    boxes.sort(key=lambda b: b[0])
    rows: list[list[tuple[float, float, float, str]]] = []
    for box in boxes:
        if rows and abs(box[0] - sum(b[0] for b in rows[-1]) / len(rows[-1])) <= tolerance:
            rows[-1].append(box)
        else:
            rows.append([box])
    return "\n".join(" ".join(b[3] for b in sorted(row, key=lambda b: b[2])) for row in rows)


class RapidOcrEngine:
    """RapidOCR on the CPU. Creating it loads the models (about a second)."""

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self._ocr = RapidOCR()
        # One ONNX session; calls from several threads would only queue behind each other.
        self._lock = threading.Lock()

    def read(self, image: Image.Image) -> str:
        import numpy as np

        # use_cls=False skips the text-angle classifier: filings are upright, and it saved
        # about 10% of the time in the measurements above.
        with self._lock:
            result, _ = self._ocr(np.asarray(image.convert("RGB"))[:, :, ::-1], use_cls=False)
        return lines_from_boxes(result or [])


_default: OcrEngine | None = None
_default_failed = False


def default_engine() -> OcrEngine | None:
    """The shared RapidOCR engine, or None when it is not installed (OCR is then skipped and
    the triage result says so)."""
    global _default, _default_failed
    if _default is None and not _default_failed:
        try:
            _default = RapidOcrEngine()
        except ImportError:
            _default_failed = True
    return _default
