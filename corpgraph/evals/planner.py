"""Score the question planner on the labelled questions in planner_cases.jsonl.

    python -m corpgraph.evals.planner [--alias fast] [--limit N] [--concurrency 1]

This calls the real models (it is not part of the offline test suite). A case passes when the
plan equals the expected one in every field except the free-text reason ("exact match"). Each run
is saved to results/planner-<timestamp>.json, and the numbers to quote come from there.

The free tiers allow only a few thousand tokens a minute, so when every model of the alias is
rate limited a case waits and tries again. A case that still has no answer is counted as a miss
and listed under "errors", apart from the cases the planner got wrong.
"""

import argparse
import asyncio
import json
import logging
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from corpgraph.llm import LLMError, get_llm
from corpgraph.models.qa import QuestionPlan
from corpgraph.qa.planner import plan_question
from corpgraph.tracing import traced_step

CASES_FILE = Path(__file__).with_name("planner_cases.jsonl")
# Fixed so "last year" has one right answer however long after it the eval is run.
EVAL_TODAY = date(2026, 6, 15)
PASS_RATE = 0.90  # PLAN.md 5.2: at least 90% exact matches
RATE_LIMIT_WAIT = 20.0  # seconds; a token-per-minute limit clears within the minute
RATE_LIMIT_TRIES = 6

FIELDS = ("intent", "period", "metric", "ownership_focus", "answerable_in_principle")


@dataclass
class Case:
    question: str
    expected: dict  # the comparable() form of the plan
    note: str | None = None


def load_cases(path: Path = CASES_FILE) -> list[Case]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            raw = json.loads(line)
            # Round trip through the model so a mistyped label fails loudly, not as a mismatch.
            expected = QuestionPlan(**raw["expected"], unanswerable_reason=None)
            cases.append(Case(raw["question"], expected.comparable(), raw.get("note")))
    return cases


def differing_fields(expected: dict, actual: dict) -> list[str]:
    return [f for f in FIELDS if expected[f] != actual[f]]


@traced_step("planner-eval-case")
async def _run_case(case: Case, alias: str) -> dict:
    row: dict = {"question": case.question, "expected": case.expected}
    for attempt in range(1, RATE_LIMIT_TRIES + 1):
        try:
            result = await plan_question(case.question, today=EVAL_TODAY, alias=alias)
            break
        except LLMError as exc:
            if attempt == RATE_LIMIT_TRIES:
                return {**row, "error": str(exc), "differs": list(FIELDS)}
            await asyncio.sleep(RATE_LIMIT_WAIT)
    actual = result.data.comparable()
    return {
        **row,
        "actual": actual,
        "differs": differing_fields(case.expected, actual),
        "reason": result.data.unanswerable_reason,
        "model": result.call.model,
        "tokens": result.call.usage.total_tokens,
        "cost_usd": result.call.cost_usd,
        "seconds": round(result.call.seconds, 2),
        "fell_back": result.call.fell_back,
    }


@traced_step("planner-eval")
async def run_eval(cases: list[Case], alias: str, concurrency: int) -> list[dict]:
    gate = asyncio.Semaphore(concurrency)

    async def one(case: Case) -> dict:
        async with gate:
            return await _run_case(case, alias)

    return list(await asyncio.gather(*(one(c) for c in cases)))


def summarise(rows: list[dict]) -> dict:
    total = len(rows)
    exact = sum(1 for r in rows if not r["differs"])
    wrong = Counter(f for r in rows for f in r["differs"])
    seconds = sorted(r["seconds"] for r in rows if "seconds" in r)
    return {
        "cases": total,
        "exact_match": exact,
        "exact_match_rate": round(exact / total, 4) if total else 0.0,
        "passes_plan_threshold": total > 0 and exact / total >= PASS_RATE,
        "field_errors": {f: wrong.get(f, 0) for f in FIELDS},
        "errors": sum(1 for r in rows if "error" in r),
        "models": dict(Counter(r.get("model", "none") for r in rows)),
        "tokens": sum(r.get("tokens", 0) for r in rows),
        "median_seconds": seconds[len(seconds) // 2] if seconds else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the question planner.")
    parser.add_argument("--alias", default="fast", help="model alias (default: fast)")
    parser.add_argument("--limit", type=int, help="only the first N cases")
    parser.add_argument("--concurrency", type=int, default=1)
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    cases = load_cases()[: args.limit]
    print(f"{len(cases)} cases, alias {args.alias}, models {get_llm().models_for(args.alias)}")
    rows = asyncio.run(run_eval(cases, args.alias, args.concurrency))
    summary = summarise(rows)

    for row in rows:
        if row["differs"]:
            print(f"\nMISS  {row['question']}  [{', '.join(row['differs'])}]")
            print(f"  expected {json.dumps(row['expected'])}")
            if "error" in row:
                print(f"  no answer: {row['error'][:300]}")
            else:
                print(f"  actual   {json.dumps(row['actual'])}")
    verdict = "PASS" if summary["passes_plan_threshold"] else "FAIL"
    print(
        f"\n{verdict}: {summary['exact_match']}/{summary['cases']} exact "
        f"({summary['exact_match_rate']:.1%}, need {PASS_RATE:.0%})"
    )
    print(f"field errors {summary['field_errors']}  models {summary['models']}")

    out = Path("results") / f"planner-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    today = EVAL_TODAY.isoformat()
    report = {"alias": args.alias, "today": today, "summary": summary, "rows": rows}
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
