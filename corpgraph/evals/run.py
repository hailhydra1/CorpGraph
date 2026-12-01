"""Component metrics: run the pipeline over the labelled dataset and score every stage (8.2).

    python -m corpgraph.evals.run [--split dev|test|all] [--methods register,ixbrl,pdf]
                                  [--only ID ...] [--type TYPE ...] [--limit N]
                                  [--no-judge] [--langsmith] [--resume RUN_ID]
    python -m corpgraph.evals.run rescore results/<run>.json [--no-judge]
    python -m corpgraph.evals.run upload  results/<run>.json
    python -m corpgraph.evals.run spot-check results/<run>.json [--n 30] [--score FILE]

`run` calls the real thing (live Companies House, live models, real OCR and Docling) on the cases
of `dataset.jsonl`, one at a time, and records for each question the whole trail: the plan, the
route, the filings chosen, the pages triaged, the text extracted from them and the answer
(`Observed`). That trail is scored against the label by `metrics.py` (what each metric means is
written there). A full run is hours, mostly OCR of scanned filings and the free model tiers' rate
limits, so every finished case is appended to `results/<run_id>.jsonl` at once and `--resume`
continues an interrupted run. When the run ends `results/<run_id>.json` holds the config, the
summary and every case, and `--langsmith` also logs it as a LangSmith experiment. The report
leaves out the text of the extracted pages, which can name people: only the `.jsonl` (ignored by
git) has it.

`rescore` applies the current metrics to a saved run without running anything, so a change to a
metric never means re-running the pipeline.
"""

import argparse
import asyncio
import json
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

from corpgraph.ch import CompaniesHouseClient
from corpgraph.config import get_settings
from corpgraph.evals.dataset import load_dataset
from corpgraph.evals.judge import (
    agreement,
    judge_answer,
    read_sample,
    sample_for_humans,
    write_sample,
)
from corpgraph.evals.metrics import (
    answer_as_shown,
    needs_judge,
    passed,
    score_case,
    summarise,
)
from corpgraph.filings import DocumentStore
from corpgraph.llm import LLM, LLMError, get_llm
from corpgraph.models.dataset import DatasetCase
from corpgraph.models.evalrun import CaseResult, ExtractedText, Observed, TriageTrail
from corpgraph.qa.pipeline import PipelineTools, answer_question, default_tools
from corpgraph.tracing import configure_tracing, traced_step

RESULTS = Path("results")
# Fixed so register answers ("now") and "the future" mean the same on every run. It is the day the
# labels were read off the registers (8.1).
EVAL_TODAY = date(2026, 11, 23)
# Tries per case when every model is rate limited, and the wait between them (the free tiers allow
# a few thousand tokens a minute).
MODEL_TRIES = 4
MODEL_WAIT = 30.0


# -- recording what the pipeline does ------------------------------------------------------------


class Recorder:
    """Wraps the heavy tools and the event hook of ONE question, keeping what they saw.

    The pipeline's `Answer` says what it concluded; the metrics also need what it did on the way
    (which pages triage chose, what text came out of them), which only these seams see."""

    def __init__(self, base: PipelineTools) -> None:
        self._base = base
        self._by_path: dict[str, str] = {}
        self._by_document: dict[str, str] = {}
        self.route: str | None = None
        self.selected: list[str] = []
        self.triage: list[TriageTrail] = []
        self.extracted: list[ExtractedText] = []

    def tools(self) -> PipelineTools:
        async def fetch_pdf(company_number: str, transaction_id: str):
            path, document_id = await self._base.fetch_pdf(company_number, transaction_id)
            self._by_path[str(path)] = transaction_id
            self._by_document[document_id] = transaction_id
            return path, document_id

        def triage(path, target, cancel):  # type: ignore[no-untyped-def]
            outcome = self._base.triage(path, target, cancel)
            self.triage.append(
                TriageTrail(
                    transaction_id=self._by_path.get(str(path), str(path)),
                    strategy=outcome.chosen_by,
                    pages=list(outcome.pages),
                    ranked=[c.page for c in outcome.candidates],
                    pages_ocrd=len(outcome.ocr_pages),
                    headers_read=len(outcome.header_pages),
                    seconds=round(outcome.seconds, 2),
                    runs=list(outcome.runs),
                )
            )
            return outcome

        def extract(path, document_id, pages, progress, cancel):  # type: ignore[no-untyped-def]
            result = self._base.extract(path, document_id, pages, progress, cancel)
            tid = self._by_document.get(document_id, document_id)
            self.extracted.extend(
                ExtractedText(transaction_id=tid, page=p.page, text=p.markdown)
                for p in result.pages
            )
            return result

        return PipelineTools(fetch_pdf=fetch_pdf, triage=triage, extract=extract)

    def on_event(self, event) -> None:  # type: ignore[no-untyped-def]
        if event.step == "route" and "route" in event.data:
            self.route = event.data["route"]
        elif event.step == "select" and "filings" in event.data:
            self.selected = [f["transaction_id"] for f in event.data["filings"]]


async def observe(
    client: CompaniesHouseClient,
    store: DocumentStore,
    base_tools: PipelineTools,
    case: DatasetCase,
    *,
    today: date,
    llm: LLM | None = None,
    wait: float = MODEL_WAIT,
) -> Observed:
    """Ask the pipeline one question and record the trail. A model outage is waited out; any other
    failure is a result (`error`), never a crash of the run."""
    started = time.perf_counter()
    error = ""
    retries = 0
    for attempt in range(1, MODEL_TRIES + 1):
        recorder = Recorder(base_tools)
        try:
            answer = await _ask(client, store, recorder, case, today, llm)
        except LLMError as exc:
            error = f"LLMError: {exc}"
            if attempt < MODEL_TRIES:
                retries += 1
                print(f"   models busy (try {attempt}); waiting {wait:g}s", flush=True)
                await asyncio.sleep(wait)
            continue
        except Exception as exc:  # noqa: BLE001  one failed case is a result, not a crash
            error = f"{type(exc).__name__}: {exc}"
            break
        return Observed(
            answer=answer,
            route=recorder.route,
            selected=recorder.selected,
            triage=recorder.triage,
            extracted=recorder.extracted,
            seconds=round(time.perf_counter() - started, 2),
            model_retries=retries,
        )
    return Observed(
        error=error[:500], seconds=round(time.perf_counter() - started, 2), model_retries=retries
    )


@traced_step("eval-case")
async def _traced(case_id: str, run) -> object:  # type: ignore[no-untyped-def]
    """Groups every LLM call of one question under one LangSmith run named after the case."""
    return await run()


async def _ask(client, store, recorder: Recorder, case: DatasetCase, today, llm):  # type: ignore[no-untyped-def]
    async def run():  # type: ignore[no-untyped-def]
        return await answer_question(
            client,
            case.company_number,
            case.question,
            store=store,
            tools=recorder.tools(),
            llm=llm,
            on_event=recorder.on_event,
            today=today,
        )

    return await _traced(case.id, run)


# -- the run ---------------------------------------------------------------------------------------


def select_cases(cases: list[DatasetCase], args: argparse.Namespace) -> list[DatasetCase]:
    if args.split != "all":
        cases = [c for c in cases if c.split == args.split]
    if args.methods:
        wanted = set(args.methods.split(","))
        cases = [c for c in cases if (c.expected_method or c.expected_status) in wanted]
    if args.only:
        cases = [c for c in cases if c.id in args.only]
    if args.type:
        cases = [c for c in cases if c.type in args.type]
    return cases[: args.limit] if args.limit else cases


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def load_partial(path: Path) -> list[CaseResult]:
    if not path.exists():
        return []
    return [
        CaseResult.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


async def score_with_judge(
    case: DatasetCase,
    observed: Observed,
    llm: LLM | None,
    prior=None,  # type: ignore[no-untyped-def]
) -> CaseResult:
    score = score_case(case, observed, judge=prior)
    if llm is not None and prior is None and needs_judge(case, observed):
        assert observed.answer is not None
        try:
            verdict = await judge_answer(llm, case, answer_as_shown(observed.answer))
        except LLMError as exc:
            print(f"   judge unavailable: {str(exc)[:120]}", flush=True)
        else:
            score = score_case(case, observed, judge=verdict)
    return CaseResult(
        id=case.id,
        split=case.split,
        type=case.type,
        company_number=case.company_number,
        question=case.question,
        expected_status=case.expected_status,
        expected_method=case.expected_method,
        expected_answer=case.expected_answer,
        observed=observed,
        score=score,
    )


def describe(result: CaseResult) -> str:
    o, s = result.observed, result.score
    if o.answer is None:
        return f"   ERROR {o.error}"
    verdict = "PASS" if passed(s) else f"FAIL at {s.failure_stage}"
    lines = [f"   {verdict} in {o.seconds}s [{o.answer.status}/{o.answer.method}] route={o.route}"]
    lines.append(f"   {o.answer.text[:300]}")
    for name in (
        "planner_intent",
        "planner_period",
        "route",
        "selection",
        "page_recall",
        "extraction",
        "status",
        "values",
        "correct",
        "citation",
    ):
        check = getattr(s, name)
        if check.applies and not check.ok:
            lines.append(f"   x {name}: {check.detail}")
    return "\n".join(lines)


def report_case(result: CaseResult) -> dict:
    """A case as the report holds it: everything but the text of the extracted pages.

    The report is committed, and accounts pages can name private individuals (signatures,
    directors' reports), which PLAN rule 7 keeps out of the repo. The full text stays in the
    run's `.jsonl`, which git ignores."""
    data = result.model_dump(mode="json")
    for page in data["observed"]["extracted"]:
        page["text"] = ""
    return data


def restore_page_text(results: list[CaseResult], partial: Path) -> list[str]:
    """Put the page text back into cases read from a report, from the run's `.jsonl`. Returns
    the ids of cases whose text could not be restored: the extraction metric cannot be scored
    without it."""
    full = {r.id: r.observed.extracted for r in load_partial(partial)}
    missing = []
    for result in results:
        pages = result.observed.extracted
        if all(p.text for p in pages):
            continue
        texts = {(p.transaction_id, p.page): p.text for p in full.get(result.id, [])}
        if any((p.transaction_id, p.page) not in texts for p in pages):
            missing.append(result.id)
            continue
        for page in pages:
            page.text = texts[(page.transaction_id, page.page)]
    return missing


def write_report(run_id: str, config: dict, results: list[CaseResult]) -> Path:
    RESULTS.mkdir(exist_ok=True)
    target = RESULTS / f"{run_id}.json"
    report = {
        "run_id": run_id,
        "config": config,
        "summary": summarise(results),
        "cases": [report_case(r) for r in results],
    }
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def print_summary(summary: dict) -> None:
    print(
        f"\n{summary['passed']}/{summary['cases']} passed end to end "
        f"(95% CI {summary['pass_ci95']}), {summary['errors']} errors"
    )
    for name, m in summary["metrics"].items():
        if m["n"]:
            print(f"  {name:20s} {m['hits']:3d}/{m['n']:<3d} {m['rate']:.1%}  CI {m['ci95']}")
    print(f"  failure stages: {summary['failure_stages']}")
    print(
        f"  latency: {summary['latency_seconds']['p50']}s median, "
        f"{summary['latency_seconds']['p90']}s p90, {summary['latency_seconds']['total']}s total"
    )
    print(f"  llm: {summary['llm']}")


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_tracing(settings)
    cases = select_cases(load_dataset(), args)
    if not cases:
        print("no cases match")
        return 1
    run_id = args.resume or f"eval-{datetime.now():%Y%m%d-%H%M%S}"
    RESULTS.mkdir(exist_ok=True)
    partial = RESULTS / f"{run_id}.jsonl"
    done = {r.id: r for r in load_partial(partial)}
    todo = [c for c in cases if c.id not in done]
    print(f"{run_id}: {len(cases)} cases ({len(done)} already done)", flush=True)

    llm = get_llm()
    judge_llm = None if args.no_judge else llm
    results = list(done.values())
    async with CompaniesHouseClient.from_settings(settings) as client:
        store = DocumentStore(Path(settings.cache_dir) / "documents")
        # One set of tools for the whole run: the Docling and OCR models load once.
        base_tools = default_tools(client, store, settings)
        try:
            for number, case in enumerate(todo, start=len(done) + 1):
                print(f"\n== [{number}/{len(cases)}] {case.id}: {case.question}", flush=True)
                observed = await observe(client, store, base_tools, case, today=EVAL_TODAY, llm=llm)
                result = await score_with_judge(case, observed, judge_llm)
                results.append(result)
                with partial.open("a", encoding="utf-8") as f:
                    f.write(result.model_dump_json() + "\n")
                print(describe(result), flush=True)
        except KeyboardInterrupt:
            print("\ninterrupted; resume with --resume", run_id)

    config = {
        "split": args.split,
        "methods": args.methods,
        "cases_selected": len(cases),
        "today": EVAL_TODAY.isoformat(),
        "git_commit": git_commit(),
        "models": {a: llm.models_for(a) for a in ("fast", "smart")},
        "judge": not args.no_judge,
    }
    target = write_report(run_id, config, results)
    summary = summarise(results)
    print_summary(summary)
    print(f"Written to {target}")
    if args.langsmith:
        from corpgraph.evals.langsmith_upload import upload

        print(f"LangSmith experiment: {upload(json.loads(target.read_text(encoding='utf-8')))}")
    return 0


# -- the other commands ---------------------------------------------------------------------


async def rescore(path: Path, no_judge: bool) -> int:
    report = json.loads(path.read_text(encoding="utf-8"))
    by_id = {c.id: c for c in load_dataset()}
    saved = [CaseResult.model_validate(raw) for raw in report["cases"]]
    partial = path.with_name(f"{report['run_id']}.jsonl")
    if missing := restore_page_text(saved, partial):
        print(
            f"The report leaves out page text, and {partial} does not have it for "
            f"{len(missing)} cases ({', '.join(missing[:5])}); keep that file next to the report."
        )
        return 1
    llm = None if no_judge else get_llm()
    results = []
    for old in saved:
        case = by_id.get(old.id)
        if case is None:
            print(f"skipped {old.id}: no longer in the dataset")
            continue
        results.append(await score_with_judge(case, old.observed, llm, prior=old.score.judge))
    target = path.with_name(path.stem + "-rescored.json")
    report["summary"] = summarise(results)
    report["cases"] = [report_case(r) for r in results]
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report["summary"])
    print(f"Written to {target}")
    return 0


def spot_check(path: Path, n: int, score_file: Path | None) -> int:
    if score_file is not None:
        print(json.dumps(agreement(read_sample(score_file)), indent=2))
        return 0
    report = json.loads(path.read_text(encoding="utf-8"))
    results = [CaseResult.model_validate(c) for c in report["cases"]]
    rows = sample_for_humans(results, n)
    target = path.with_name(path.stem + "-human.jsonl")
    write_sample(rows, target)
    print(f"{len(rows)} cases written to {target}.")
    print('Set "human_correct" to true or false on each line, then run with --score', target)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m corpgraph.evals.run")
    sub = parser.add_subparsers(dest="command")
    p_run = sub.add_parser("run", help="run the pipeline over the dataset (the default)")
    for p in (p_run, parser):
        p.add_argument("--split", choices=["dev", "test", "all"], default="all")
        p.add_argument("--methods", help="comma list of expected methods: register,ixbrl,pdf,...")
        p.add_argument("--only", nargs="*")
        p.add_argument("--type", nargs="*")
        p.add_argument("--limit", type=int)
        p.add_argument("--no-judge", action="store_true")
        p.add_argument("--langsmith", action="store_true", help="also log a LangSmith experiment")
        p.add_argument("--resume", metavar="RUN_ID")
    p_re = sub.add_parser("rescore", help="re-score a saved run with the current metrics")
    p_re.add_argument("file", type=Path)
    p_re.add_argument("--no-judge", action="store_true")
    p_up = sub.add_parser("upload", help="log a saved run as a LangSmith experiment")
    p_up.add_argument("file", type=Path)
    p_sc = sub.add_parser("spot-check", help="sample cases for a person to label, or score labels")
    p_sc.add_argument("file", type=Path)
    p_sc.add_argument("--n", type=int, default=30)
    p_sc.add_argument("--score", type=Path)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if args.command == "rescore":
        sys.exit(asyncio.run(rescore(args.file, args.no_judge)))
    if args.command == "upload":
        from corpgraph.evals.langsmith_upload import upload

        configure_tracing(get_settings())
        print(upload(json.loads(args.file.read_text(encoding="utf-8"))))
        return
    if args.command == "spot-check":
        sys.exit(spot_check(args.file, args.n, args.score))
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
