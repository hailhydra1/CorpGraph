import argparse
import asyncio
import sys

from corpgraph.ch import CompaniesHouseClient, CompaniesHouseError, NotFoundError
from corpgraph.config import get_settings
from corpgraph.snapshot import build_snapshot, render_snapshot


async def run(number: str, as_json: bool) -> int:
    async with CompaniesHouseClient.from_settings(get_settings()) as client:
        try:
            snap = await build_snapshot(client, number)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
        except NotFoundError:
            print(f"No company with number {number}.", file=sys.stderr)
            return 1
        except CompaniesHouseError as exc:
            print(f"Companies House error: {exc}", file=sys.stderr)
            return 1
    print(snap.model_dump_json(indent=2) if as_json else render_snapshot(snap))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m corpgraph.snapshot", description="Print a Companies House snapshot."
    )
    parser.add_argument("company_number", help="e.g. 00445790 or SC123456")
    parser.add_argument("--json", action="store_true", help="print the snapshot as JSON")
    args = parser.parse_args()
    # Company and officer names can contain characters a Windows console cannot encode.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(run(args.company_number, args.json)))


if __name__ == "__main__":
    main()
