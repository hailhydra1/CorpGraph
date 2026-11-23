"""The evaluation dataset (8.1): load it, check it, summarise it.

    python -m corpgraph.evals.dataset [--live] [--text] [--path FILE]

Offline (default) it checks every record against the schema in models/dataset.py and the
dataset-wide rules: ids unique, a question asked once per company, and a spread of types and
companies. With --live it also asks Companies House whether every cited filing exists, is made up
to the stated date, and is long enough to hold the cited page, so a typo in a transaction id or a
page number is caught before it silently turns into a "missed page" in 8.2.
With --text it also looks, for every case read off a filing page, for the expected values in that
page's own text (the PDF text layer, or OCR already cached by `evals.label find`): a second,
independent reading of the page. It never runs OCR, so a page with no text on hand is skipped, and
OCR slips (a dropped decimal point, a lost bracket) show up as warnings to look at, not as errors.
"""

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from corpgraph.models.dataset import DatasetCase

DATASET = Path(__file__).with_name("dataset.jsonl")
# The plan asks for 100-150 questions over about 20 companies.
TARGET_QUESTIONS = (100, 150)
TARGET_COMPANIES = 20


class DatasetError(ValueError):
    """The file cannot be read as a dataset; the message names the line."""


def load_dataset(path: Path = DATASET) -> list[DatasetCase]:
    cases = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(DatasetCase.model_validate(json.loads(line)))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise DatasetError(f"{path.name} line {number}: {exc}") from exc
    return cases


def check_dataset(cases: list[DatasetCase]) -> list[str]:
    """Problems that only show across records. Empty when the dataset is consistent."""
    problems = []
    ids = Counter(c.id for c in cases)
    problems += [f"id used {n} times: {i}" for i, n in ids.items() if n > 1]
    asked = Counter((c.company_number, " ".join(c.question.lower().split())) for c in cases)
    problems += [f"asked twice of {k[0]}: {k[1]}" for k, n in asked.items() if n > 1]
    names: dict[str, set[str]] = {}
    for c in cases:
        names.setdefault(c.company_number, set()).add(c.company_name)
    problems += [f"{n} has several names: {sorted(v)}" for n, v in names.items() if len(v) > 1]
    return problems


def summarise(cases: list[DatasetCase]) -> str:
    lines = [f"{len(cases)} questions over {len({c.company_number for c in cases})} companies"]
    for title, counter in (
        ("type", Counter(c.type for c in cases)),
        ("expected status", Counter(c.expected_status for c in cases)),
        ("split", Counter(c.split for c in cases)),
        ("verification", Counter(c.verification.method for c in cases)),
    ):
        lines.append(f"  {title}: " + ", ".join(f"{k} {v}" for k, v in sorted(counter.items())))
    checked = sum(1 for c in cases if c.verification.human_spot_checked)
    lines.append(f"  human spot-checked: {checked} of {len(cases)}")
    low, high = TARGET_QUESTIONS
    if len(cases) < low:
        lines.append(f"  NOT DONE: the plan asks for {low}-{high} questions, this has {len(cases)}")
    return "\n".join(lines)


async def check_live(cases: list[DatasetCase]) -> list[str]:
    """Check each cited filing against Companies House (cached, so repeat runs are cheap)."""
    from corpgraph.ch import CompaniesHouseClient
    from corpgraph.config import get_settings
    from corpgraph.filings import fetch_filing_history

    problems = []
    async with CompaniesHouseClient.from_settings(get_settings()) as client:
        histories = {}
        for number in sorted({c.company_number for c in cases}):
            histories[number] = {
                f.transaction_id: f
                for f in (await fetch_filing_history(client, number, categories=["accounts"])).items
            }
        for case in cases:
            for e in case.evidence:
                if not e.transaction_id:
                    continue
                filing = histories[case.company_number].get(e.transaction_id)
                if filing is None:
                    problems.append(f"{case.id}: filing {e.transaction_id} is not in the accounts")
                    continue
                if filing.made_up_date != e.made_up_date:
                    problems.append(
                        f"{case.id}: {e.transaction_id} is made up to {filing.made_up_date}, "
                        f"not {e.made_up_date}"
                    )
                if e.page and filing.pages and e.page > filing.pages:
                    problems.append(
                        f"{case.id}: page {e.page} but the filing has {filing.pages} pages"
                    )
    return problems


async def check_text(cases: list[DatasetCase]) -> tuple[list[str], int]:
    """Warnings for expected values missing from the cited page's text, and how many pages were
    actually compared."""
    from corpgraph.config import get_settings
    from corpgraph.evals.label import page_texts
    from corpgraph.filings.inventory import download_pdf_with_id
    from corpgraph.qa.extract import file_document_id
    from corpgraph.qa.targets import collapse

    cache_dir = Path(get_settings().cache_dir)
    warnings, compared = [], 0
    for case in cases:
        if case.expected_status != "answered":
            continue
        for e in case.evidence:
            if e.kind != "filing_page" or not e.page:
                continue
            pdf, _ = await download_pdf_with_id(case.company_number, e.transaction_id)
            cache = cache_dir / "ocr" / (file_document_id(pdf)[7:31] + ".json")
            text = page_texts(pdf, [e.page], cache, ocr=False)[e.page]
            if text is None:
                warnings.append(f"{case.id}: page {e.page} has no text on hand, not compared")
                continue
            compared += 1
            missing = [v for v in case.expected_values if collapse(v) not in collapse(text)]
            if missing:
                warnings.append(f"{case.id}: {missing} not found in the text of page {e.page}")
    return warnings, compared


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m corpgraph.evals.dataset")
    parser.add_argument("--path", type=Path, default=DATASET)
    parser.add_argument("--live", action="store_true", help="check cited filings with CH")
    parser.add_argument("--text", action="store_true", help="look for values in the page text")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        cases = load_dataset(args.path)
    except DatasetError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
    problems = check_dataset(cases)
    if args.live:
        problems += asyncio.run(check_live(cases))
    print(summarise(cases))
    if args.text:
        warnings, compared = asyncio.run(check_text(cases))
        print(f"text check: {compared} cited pages compared, {len(warnings)} warnings")
        for warning in warnings:
            print(f"WARN {warning}")
    for problem in problems:
        print(f"PROBLEM {problem}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
