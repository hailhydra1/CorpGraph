import argparse
import asyncio
import json
import sys
from pathlib import Path

from corpgraph.ch import CompaniesHouseClient, CompaniesHouseError, NotFoundError
from corpgraph.config import get_settings
from corpgraph.filings import DocumentStore
from corpgraph.llm import LLMError
from corpgraph.qa import llm_tiebreaker, plan_question, route_question, select_filings
from corpgraph.qa.figures import read_figures, render_figures
from corpgraph.tracing import configure_tracing


async def run(number: str, question: str, as_json: bool) -> int:
    settings = get_settings()
    configure_tracing(settings)
    try:
        planned = await plan_question(question)
        async with CompaniesHouseClient.from_settings(settings) as client:
            result = await route_question(client, number, planned.data, question=question)
            selection = None
            figures = []
            if result.route == "filings":
                selection = await select_filings(
                    client, number, planned.data, question=question, tiebreaker=llm_tiebreaker()
                )
                # Financial questions: the tagged figures of any iXBRL filing, no OCR needed.
                store = DocumentStore(Path(settings.cache_dir) / "documents")
                figures = await read_figures(client, store, number, planned.data, selection)
    except (ValueError, LLMError) as exc:
        print(exc, file=sys.stderr)
        return 2
    except NotFoundError:
        print(f"No company with number {number}.", file=sys.stderr)
        return 1
    except CompaniesHouseError as exc:
        print(f"Companies House error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        print(
            json.dumps(
                {
                    "route": result.model_dump(mode="json"),
                    "selection": selection.model_dump(mode="json") if selection else None,
                    "figures": [f.model_dump(mode="json") for f in figures],
                },
                indent=2,
            )
        )
        return 0
    print(f"plan:  {planned.data.model_dump_json()}")
    print(f"route: {result.route}")
    if result.answer:
        print(f"\n{result.answer}")
    if result.reason:
        print(f"\n{result.reason}")
    for fact in result.facts:
        print(f"  - {fact}")
    for caveat in result.caveats:
        print(f"  ! {caveat}")
    if selection:
        print(f"\nfilings to read (categories: {', '.join(selection.categories)}):")
        for s in selection.selected:
            formats = "iXBRL" if s.has_ixbrl else "PDF" if s.has_pdf else "format unknown"
            print(f"  {s.rank}. {s.filing.transaction_id} [{formats}] {s.reason}")
        for note in selection.notes:
            print(f"  ! {note}")
    if figures:
        print("\nfigures from the iXBRL tags (no OCR):")
        print(render_figures(figures))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m corpgraph.qa",
        description="Plan a question and answer it from structured data, or say it needs filings.",
    )
    parser.add_argument("company_number", help="e.g. 00445790 or SC123456")
    parser.add_argument("question")
    parser.add_argument("--json", action="store_true", help="print the route result as JSON")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(run(args.company_number, args.question, args.json)))


if __name__ == "__main__":
    main()
