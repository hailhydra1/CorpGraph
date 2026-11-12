"""Score page triage on labelled pages of real scanned filings, without re-running OCR.

    python -m corpgraph.evals.triage_replay                     # replay the labelled cases
    python -m corpgraph.evals.triage_replay --build-ocr-cache   # first: OCR every page (slow)

The labels (corpgraph/evals/triage_cases.jsonl) name a PDF by its content hash and give the page
that holds the answer, which was found by reading the OCR text of the whole document. Only those
numbers are committed, no filing text. The PDFs are the ones the Document API downloaded into
<cache_dir>/documents (see `python -m corpgraph.filings.inventory --company N --filing TID`).

OCR is the slow part (about 5-10 s a page), so `--build-ocr-cache` reads every page once and keeps
the text in <cache_dir>/ocr/<hash>.json. After that a replay takes seconds: triage runs for real,
but its OCR engine answers from that text. A title strip (the top of a page, see ocr.py) is
answered with the first five lines of the page; on two real pages the real strip returned the
running header and the title within its first lines, and a real run of the header scan agreed with
the replay (EVALS.md). The chain is replayed twice, as it is, and with the outline strategy
removed (the case of a scan whose contents page cannot be read), and the result of each case is
saved to results/triage-<timestamp>.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pypdfium2 as pdfium

from corpgraph.config import get_settings
from corpgraph.models.qa import Period, QuestionPlan
from corpgraph.qa import triage as triage_module
from corpgraph.qa.extract import file_document_id
from corpgraph.qa.targets import target_for
from corpgraph.qa.triage import OcrStrategy, TextLayerStrategy, triage_pdf

CASES_FILE = Path(__file__).with_name("triage_cases.jsonl")
STRIP_LINES = 5


class ReplayOcr:
    """An OCR engine that answers from saved text. The 'image' it is given is a page number (see
    `replay_triage`), or a ("strip", page number) pair for the top of a page."""

    def __init__(self, texts: dict[str, str]) -> None:
        self._texts = texts
        self.pages_read: list[int] = []
        self.strips_read = 0

    def read(self, image) -> str:  # type: ignore[no-untyped-def]
        if isinstance(image, tuple):
            self.strips_read += 1
            lines = [line for line in self._texts[str(image[1])].splitlines() if line.strip()]
            return "\n".join(lines[:STRIP_LINES])
        self.pages_read.append(image)
        return self._texts[str(image)]


def load_cases() -> list[dict]:
    return [
        json.loads(line) for line in CASES_FILE.read_text(encoding="utf-8").splitlines() if line
    ]


def plan_for(case: dict) -> QuestionPlan:
    return QuestionPlan(
        intent=case["intent"],
        period=Period(kind="none", year=None, end_year=None, as_of=None),
        metric=case["metric"],
        ownership_focus=case["focus"],
        answerable_in_principle=True,
        unanswerable_reason=None,
    )


def find_documents(cache_dir: Path) -> dict[str, Path]:
    """Cached PDFs by content hash."""
    found = {}
    for path in sorted((cache_dir / "documents").glob("*.pdf")):
        found[file_document_id(path)] = path
    return found


def ocr_cache_path(cache_dir: Path, document: str) -> Path:
    return cache_dir / "ocr" / (document.removeprefix("sha256:")[:24] + ".json")


def build_ocr_cache(pdf: Path, target: Path) -> None:
    """OCR every page of `pdf` (resumable) into `target`."""
    from corpgraph.qa.ocr import OCR_SCALE, RapidOcrEngine, render_page

    target.parent.mkdir(parents=True, exist_ok=True)
    texts = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    engine = RapidOcrEngine()
    document = pdfium.PdfDocument(str(pdf))
    try:
        for number in range(1, len(document) + 1):
            if str(number) in texts:
                continue
            started = time.perf_counter()
            texts[str(number)] = engine.read(render_page(document, number, OCR_SCALE))
            print(
                f"  page {number}/{len(document)} {time.perf_counter() - started:.1f}s", flush=True
            )
            if number % 5 == 0:
                target.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    finally:
        document.close()
    target.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")


def replay_triage(pdf: Path, texts: dict[str, str], case: dict, *, outline: bool) -> dict:
    """Run the real triage chain on `pdf` with OCR answered from `texts`."""
    engine = ReplayOcr(texts)
    # The reader renders a page and hands the bitmap to the engine; here the "bitmap" is the page
    # number, which is all the replay engine needs.
    saved = triage_module.render_page, triage_module.crop_header
    triage_module.render_page = lambda document, page, scale=1.5: page  # type: ignore[assignment]
    triage_module.crop_header = lambda image: ("strip", image)  # type: ignore[assignment]
    try:
        target = target_for(plan_for(case))
        assert target is not None
        outcome = triage_pdf(
            pdf,
            target,
            engine=engine,  # type: ignore[arg-type]
            strategies=None if outline else [TextLayerStrategy(), OcrStrategy()],
        )
    finally:
        triage_module.render_page, triage_module.crop_header = saved  # type: ignore[assignment]
    answer = case["answer_page"]
    return {
        "hit": answer in outcome.pages,
        "top": outcome.candidates[0].page if outcome.candidates else None,
        "top_is_answer": bool(outcome.candidates) and outcome.candidates[0].page == answer,
        "chosen_by": outcome.chosen_by,
        "pages": outcome.pages,
        "full_pages_read": len(engine.pages_read),
        "strips_read": engine.strips_read,
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m corpgraph.evals.triage_replay")
    parser.add_argument("--build-ocr-cache", action="store_true", help="OCR every page first")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cache_dir = Path(get_settings().cache_dir)
    cases = load_cases()
    documents = find_documents(cache_dir)

    missing = sorted({c["document"] for c in cases} - set(documents))
    if missing:
        print(f"PDFs not in {cache_dir / 'documents'}: {', '.join(m[:19] for m in missing)}")
        sys.exit(1)
    if args.build_ocr_cache:
        for document in sorted({c["document"] for c in cases}):
            print(f"OCR of {document[:19]} ...")
            build_ocr_cache(documents[document], ocr_cache_path(cache_dir, document))
    texts_by_document = {}
    for document in sorted({c["document"] for c in cases}):
        path = ocr_cache_path(cache_dir, document)
        if not path.exists():
            print(f"No OCR text for {document[:19]}: run with --build-ocr-cache first.")
            sys.exit(1)
        texts_by_document[document] = json.loads(path.read_text(encoding="utf-8"))

    results = []
    for outline in (True, False):
        label = "full chain" if outline else "no outline (contents page unreadable)"
        rows = []
        for case in cases:
            run = replay_triage(
                documents[case["document"]],
                texts_by_document[case["document"]],
                case,
                outline=outline,
            )
            rows.append({**case, **run})
            print(
                f"  {'HIT ' if run['hit'] else 'MISS'} {case['name'][:12]:12} "
                f"{(case['metric'] or case['focus'])[:18]:18} answer p{case['answer_page']:<4} "
                f"top {run['top']!s:<4} by {run['chosen_by']!s:9} "
                f"full pages {run['full_pages_read']:<3} strips {run['strips_read']:<3}"
            )
        hits = sum(r["hit"] for r in rows)
        tops = sum(r["top_is_answer"] for r in rows)
        print(
            f"== {label}: answer page in the pages to extract {hits}/{len(rows)}, "
            f"ranked first {tops}/{len(rows)}\n"
        )
        results.append({"label": label, "hits": hits, "top1": tops, "cases": rows})

    out = Path("results")
    out.mkdir(exist_ok=True)
    path = out / f"triage-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
