"""End-to-end answer check (7.1 Done-when: questions answered end to end with correct citations).

    python -m corpgraph.evals.answers [--only ID ...] [--skip-slow] [--no-save]

Runs the real pipeline (live Companies House, live models, real OCR and Docling) on the labelled
questions in answer_cases.jsonl and checks each answer against what was read off the filing:

  status   the pipeline's verdict (answered, not_in_filing, not_answerable, ...);
  method   where the answer came from (register, ixbrl, pdf);
  contains every string, compared on letters and digits only (so "£178,131" matches "178131");
  cite     a verified citation of the right filing (by the date its accounts are made up to) and,
           for a page citation, one of the right pages.

A case passes only if every check does: a right number with the wrong page is a failure, because
the citation is half of the answer. Results are written to results/answers-<timestamp>.json.
"""

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from corpgraph.ch import CompaniesHouseClient
from corpgraph.config import get_settings
from corpgraph.filings import DocumentStore
from corpgraph.llm import LLMError
from corpgraph.models.answer import Answer
from corpgraph.qa.pipeline import answer_question, default_tools
from corpgraph.qa.targets import collapse
from corpgraph.tracing import configure_tracing

CASES = Path(__file__).with_name("answer_cases.jsonl")
# Tries per case when every model is rate limited or down, and the wait between them.
MODEL_TRIES = 4
MODEL_WAIT = 30.0


@dataclass
class Case:
    id: str
    company: str
    question: str
    status: str
    method: str | None = None
    contains: list[str] = field(default_factory=list)
    # Accounts made up to this date (ISO), and the PDF pages that hold the answer.
    cite_as_at: str | None = None
    cite_pages: list[int] = field(default_factory=list)
    # The question is slow (a long scan): left out by --skip-slow.
    slow: bool = False
    note: str = ""


def load_cases(path: Path = CASES) -> list[Case]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            raw = json.loads(line)
            cases.append(Case(**raw))
    return cases


def check(case: Case, answer: Answer) -> dict[str, bool]:
    """Each check on its own; a case passes when all of them are True."""
    checks = {"status": answer.status == case.status}
    if case.method:
        checks["method"] = answer.method == case.method
    haystack = collapse(answer.text)
    for needle in case.contains:
        checks[f"contains {needle}"] = collapse(needle) in haystack
    if case.cite_as_at:
        as_at = {f.transaction_id: f.as_at for f in answer.filings_read}
        right = [
            c
            for c in answer.citations
            if c.verified
            and c.transaction_id
            and as_at.get(c.transaction_id) == case.cite_as_at
            and (not case.cite_pages or c.page in case.cite_pages)
        ]
        checks[
            f"cites accounts to {case.cite_as_at}"
            + (f" p{case.cite_pages}" if case.cite_pages else "")
        ] = bool(right)
    return checks


async def run(cases: list[Case], save: bool) -> int:
    settings = get_settings()
    configure_tracing(settings)
    records = []
    async with CompaniesHouseClient.from_settings(settings) as client:
        store = DocumentStore(Path(settings.cache_dir) / "documents")
        # One set of tools for every case: the Docling models are loaded once.
        tools = default_tools(client, store, settings)
        for case in cases:
            print(f"\n== {case.id}: {case.question}", flush=True)
            started = time.perf_counter()
            answer = None
            error = ""
            for attempt in range(1, MODEL_TRIES + 1):
                try:
                    answer = await answer_question(
                        client, case.company, case.question, store=store, tools=tools
                    )
                    break
                except LLMError as exc:
                    # The free tiers are limited to a few thousand tokens a minute: wait and
                    # ask again. Only model failures are retried, never a wrong answer.
                    error = f"LLMError: {exc}"
                    if attempt < MODEL_TRIES:
                        print(
                            f"   models busy (try {attempt}); waiting {MODEL_WAIT:g}s", flush=True
                        )
                        await asyncio.sleep(MODEL_WAIT)
                except Exception as exc:  # noqa: BLE001  a failed case is a result, not a crash
                    error = f"{type(exc).__name__}: {exc}"
                    break
            if answer is None:
                records.append({"id": case.id, "error": error, "passed": False})
                print(f"   ERROR {error[:300]}")
                continue
            seconds = round(time.perf_counter() - started, 1)
            checks = check(case, answer)
            passed = all(checks.values())
            print(
                f"   {'PASS' if passed else 'FAIL'} in {seconds}s [{answer.status}/{answer.method}]"
            )
            print(f"   {answer.text}")
            for name, ok in checks.items():
                if not ok:
                    print(f"   x {name}")
            for c in answer.citations:
                print(f"   - {c.label} p{c.page} verified={c.verified}: {c.quote}")
            records.append(
                {
                    "id": case.id,
                    "passed": passed,
                    "checks": checks,
                    "seconds": seconds,
                    "answer": answer.model_dump(mode="json", exclude={"plan"}),
                    "plan": answer.plan.model_dump(mode="json") if answer.plan else None,
                }
            )
    passed = sum(1 for r in records if r["passed"])
    print(f"\n{passed}/{len(records)} passed")
    if save:
        out = Path("results")
        out.mkdir(exist_ok=True)
        target = out / f"answers-{time.strftime('%Y%m%d-%H%M%S')}.json"
        target.write_text(
            json.dumps({"passed": passed, "total": len(records), "cases": records}, indent=2),
            encoding="utf-8",
        )
        print(f"Written to {target}")
    return 0 if passed == len(records) else 1


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m corpgraph.evals.answers")
    parser.add_argument("--only", nargs="*", help="case ids to run")
    parser.add_argument("--skip-slow", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    cases = load_cases()
    if args.only:
        cases = [c for c in cases if c.id in args.only]
    if args.skip_slow:
        cases = [c for c in cases if not c.slow]
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(run(cases, not args.no_save)))


if __name__ == "__main__":
    main()
