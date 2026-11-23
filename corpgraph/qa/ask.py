"""Ask a question about a company and watch the pipeline answer it (7.1).

    python -m corpgraph.qa.ask 00445790 "What was the turnover in 2026?" [--json] [--quiet]
        [--no-ocr] [--max-filings N]

Progress goes to stderr as it happens; the answer, with its citations, goes to stdout.
"""

import argparse
import asyncio
import logging
import sys
import time

from corpgraph.ch import CompaniesHouseClient, CompaniesHouseError, NotFoundError
from corpgraph.config import get_settings
from corpgraph.llm import LLMConfigError, LLMError
from corpgraph.models.answer import Answer, PipelineEvent
from corpgraph.qa.pipeline import DEFAULT_MAX_FILINGS, answer_question
from corpgraph.tracing import configure_tracing


def render_answer(answer: Answer) -> str:
    lines = [f"[{answer.status}] {answer.text}"]
    for citation in answer.citations:
        where = f"filing {citation.transaction_id}" if citation.transaction_id else "register"
        page = f" page {citation.page}" if citation.page else ""
        mark = "" if citation.verified else "  (UNVERIFIED)"
        lines.append(f"  [{citation.source_id}] {citation.label} ({where}{page}){mark}")
        if citation.quote:
            lines.append(f'      "{citation.quote}"')
    for fact in answer.facts:
        lines.append(f"  - {fact}")
    for caveat in answer.caveats:
        lines.append(f"  ! {caveat}")
    steps = ", ".join(f"{k} {v:g}s" for k, v in answer.timings.items())
    tokens = sum(c.prompt_tokens + c.completion_tokens for c in answer.llm_calls)
    lines.append(f"  ({steps}; {len(answer.llm_calls)} model calls, {tokens} tokens)")
    return "\n".join(lines)


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_tracing(settings)
    started = time.perf_counter()

    def on_event(event: PipelineEvent) -> None:
        if not args.quiet:
            print(
                f"[{time.perf_counter() - started:6.1f}s] {event.step}: {event.message}",
                file=sys.stderr,
            )

    try:
        async with CompaniesHouseClient.from_settings(settings) as client:
            answer = await answer_question(
                client,
                args.company_number,
                args.question,
                on_event=on_event,
                max_filings=args.max_filings,
                use_ocr=not args.no_ocr,
            )
    except (ValueError, LLMConfigError) as exc:
        print(exc, file=sys.stderr)
        return 2
    except LLMError as exc:
        print(f"No language model could answer: {exc}", file=sys.stderr)
        return 2
    except NotFoundError:
        print(f"No company with number {args.company_number}.", file=sys.stderr)
        return 1
    except CompaniesHouseError as exc:
        print(f"Companies House error: {exc}", file=sys.stderr)
        return 1
    print(answer.model_dump_json(indent=2) if args.json else render_answer(answer))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m corpgraph.qa.ask",
        description="Answer a question about a UK company from Companies House data and filings.",
    )
    parser.add_argument("company_number", help="e.g. 00445790 or SC123456")
    parser.add_argument("question")
    parser.add_argument("--json", action="store_true", help="print the answer as JSON")
    parser.add_argument("--quiet", action="store_true", help="no progress on stderr")
    parser.add_argument("--no-ocr", action="store_true", help="never OCR a page (fast, scans fail)")
    parser.add_argument("--max-filings", type=int, default=DEFAULT_MAX_FILINGS)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stderr)
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
