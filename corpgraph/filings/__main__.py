import argparse
import asyncio
import sys

from corpgraph.ch import CompaniesHouseClient, CompaniesHouseError, NotFoundError
from corpgraph.config import get_settings
from corpgraph.filings import fetch_filing_history, fetch_filing_page, render_filings

DEFAULT_LIMIT = 25


async def run(number: str, categories: list[str], show_all: bool, limit: int, as_json: bool) -> int:
    async with CompaniesHouseClient.from_settings(get_settings()) as client:
        try:
            if show_all:
                history = await fetch_filing_history(client, number, categories=categories)
            else:
                history = await fetch_filing_page(
                    client, number, categories=categories, items_per_page=limit
                )
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
        except NotFoundError:
            print(f"No company with number {number}.", file=sys.stderr)
            return 1
        except CompaniesHouseError as exc:
            print(f"Companies House error: {exc}", file=sys.stderr)
            return 1
    print(history.model_dump_json(indent=2) if as_json else render_filings(history))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m corpgraph.filings",
        description="Print the filing history of a UK company, newest first.",
    )
    parser.add_argument("company_number", help="e.g. 00519500 or SC123456")
    parser.add_argument(
        "--category",
        default="",
        help="comma-separated filter, e.g. accounts or officers,address (default: all)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"how many to show, 1-100 (default {DEFAULT_LIMIT})",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="fetch every page (thousands of filings for a large company)",
    )
    parser.add_argument("--json", action="store_true", help="print as JSON")
    args = parser.parse_args()
    categories = [c.strip() for c in args.category.split(",") if c.strip()]
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(run(args.company_number, categories, args.all, args.limit, args.json)))


if __name__ == "__main__":
    main()
