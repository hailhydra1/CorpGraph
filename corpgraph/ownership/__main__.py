import argparse
import asyncio
import sys

from corpgraph.ch import CompaniesHouseClient, CompaniesHouseError, NotFoundError
from corpgraph.config import get_settings
from corpgraph.ownership import DEFAULT_MAX_DEPTH, build_ownership_chain, render_chain


async def run(number: str, max_depth: int, as_json: bool) -> int:
    async with CompaniesHouseClient.from_settings(get_settings()) as client:
        try:
            chain = await build_ownership_chain(client, number, max_depth)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
        except NotFoundError:
            print(f"No company with number {number}.", file=sys.stderr)
            return 1
        except CompaniesHouseError as exc:
            print(f"Companies House error: {exc}", file=sys.stderr)
            return 1
    print(chain.model_dump_json(indent=2) if as_json else render_chain(chain))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m corpgraph.ownership",
        description="Print the active ownership chain above a UK company.",
    )
    parser.add_argument("company_number", help="e.g. 00519500 or SC123456")
    parser.add_argument(
        "--max-depth",
        type=int,
        default=DEFAULT_MAX_DEPTH,
        help=f"most steps to climb above the company (default {DEFAULT_MAX_DEPTH})",
    )
    parser.add_argument("--json", action="store_true", help="print the graph as JSON")
    args = parser.parse_args()
    # Company names can contain characters a Windows console cannot encode.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(run(args.company_number, args.max_depth, args.json)))


if __name__ == "__main__":
    main()
