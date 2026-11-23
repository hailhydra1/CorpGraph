"""Helper for labelling the evaluation dataset by hand (8.1).

    python -m corpgraph.evals.label accounts <company>
    python -m corpgraph.evals.label find <company> <transaction_id> "ultimate parent" --pages 20-39
    python -m corpgraph.evals.label render <company> <transaction_id> --pages 5,7-9 --out DIR

`accounts` lists a company's accounts filings (the made-up date is the period a question is
about, the transaction id is what a dataset record cites). `render` writes the chosen PDF pages
as PNG images so they can be read by eye: the answer and its page number in the dataset come from
the image, never from the pipeline being evaluated. `find` only points at where to look (it OCRs
the pages asked for, keeping the text in the same cache the triage replay uses); a label is
recorded only after the rendered page has been read.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import pypdfium2 as pdfium

from corpgraph.ch import CompaniesHouseClient
from corpgraph.config import get_settings
from corpgraph.filings import fetch_filing_history
from corpgraph.filings.inventory import download_pdf_with_id
from corpgraph.qa.extract import file_document_id
from corpgraph.qa.ocr import OCR_SCALE, render_page
from corpgraph.qa.targets import collapse


def parse_pages(text: str) -> list[int]:
    """'3,5-7' -> [3, 5, 6, 7]."""
    pages: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        low, _, high = part.partition("-")
        first, last = int(low), int(high or low)
        if first < 1 or last < first:
            raise ValueError(f"bad page range: {part!r}")
        pages.extend(range(first, last + 1))
    return pages


def render_pages(pdf: Path, pages: list[int], out: Path, scale: float) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    document = pdfium.PdfDocument(str(pdf))
    try:
        if max(pages) > len(document):
            raise ValueError(f"the PDF has {len(document)} pages, asked for {max(pages)}")
        paths = []
        for number in pages:
            target = out / f"{pdf.stem[:12]}-p{number:03d}.png"
            render_page(document, number, scale).save(target)
            paths.append(target)
        return paths
    finally:
        document.close()


def page_texts(
    pdf: Path, pages: list[int], cache: Path, *, ocr: bool = True
) -> dict[int, str | None]:
    """Text of `pages`: the text layer where there is one, else OCR (kept in `cache`, resumable).

    With ocr=False a page with neither a text layer nor cached text is None: OCR never runs."""
    from corpgraph.qa.ocr import RapidOcrEngine

    texts: dict[str, str] = json.loads(cache.read_text("utf-8")) if cache.exists() else {}
    engine = None
    document = pdfium.PdfDocument(str(pdf))
    try:
        for number in pages:
            if str(number) in texts:
                continue
            page = document[number - 1]
            layer = page.get_textpage().get_text_range()
            page.close()
            if len(layer.strip()) >= 20:
                texts[str(number)] = layer
                continue
            if not ocr:
                continue
            engine = engine or RapidOcrEngine()
            texts[str(number)] = engine.read(render_page(document, number, OCR_SCALE))
            print(f"  OCR page {number}", file=sys.stderr, flush=True)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    finally:
        document.close()
    return {n: texts.get(str(n)) for n in pages}


def find_phrases(texts: dict[int, str | None], phrases: list[str]) -> dict[str, list[int]]:
    """For each phrase, the pages whose text contains it (spaces and punctuation ignored)."""
    return {
        phrase: [
            n for n, text in sorted(texts.items()) if text and collapse(phrase) in collapse(text)
        ]
        for phrase in phrases
    }


async def list_accounts(number: str) -> list[str]:
    async with CompaniesHouseClient.from_settings(get_settings()) as client:
        history = await fetch_filing_history(client, number, categories=["accounts"])
    rows = [
        f"{f.made_up_date or '-':<11}{f.transaction_id:<30}{f.type:<8}"
        f"{(f.accounts_type or f.description or '-')[:34]:<35}"
        f"{'pdf' if f.document_id else 'no-doc':<7}{f.pages or '-'}"
        for f in history.items
        if f.made_up_date
    ]
    header = (
        "made up to  "
        + "transaction id".ljust(30)
        + "form    "
        + "accounts type".ljust(35)
        + "doc    pages"
    )
    return [header] + rows


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m corpgraph.evals.label")
    sub = parser.add_subparsers(dest="command", required=True)
    accounts = sub.add_parser("accounts", help="list a company's accounts filings")
    accounts.add_argument("company")
    find = sub.add_parser("find", help="list the pages that mention a phrase (OCRs what it needs)")
    find.add_argument("company")
    find.add_argument("transaction_id")
    find.add_argument("phrases", nargs="+")
    find.add_argument("--pages", required=True, type=parse_pages)
    find.add_argument("--show", action="store_true", help="print the matching lines too")
    render = sub.add_parser("render", help="render PDF pages to PNG")
    render.add_argument("company")
    render.add_argument("transaction_id")
    render.add_argument("--pages", required=True, type=parse_pages)
    render.add_argument("--out", required=True, type=Path)
    render.add_argument("--scale", type=float, default=1.6)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.command == "accounts":
        print("\n".join(asyncio.run(list_accounts(args.company))))
    else:
        pdf, document_id = asyncio.run(download_pdf_with_id(args.company, args.transaction_id))
        if args.command == "render":
            for path in render_pages(pdf, args.pages, args.out, args.scale):
                print(path)
            return
        cache = Path(get_settings().cache_dir) / "ocr" / (file_document_id(pdf)[7:31] + ".json")
        texts = page_texts(pdf, args.pages, cache)
        for phrase, found in find_phrases(texts, args.phrases).items():
            print(f"{phrase!r}: pages {found or 'none'}")
            if args.show:
                for n in found:
                    for line in texts[n].splitlines():
                        if collapse(phrase) in collapse(line):
                            print(f"  p{n}: {line.strip()}")


if __name__ == "__main__":
    main()
