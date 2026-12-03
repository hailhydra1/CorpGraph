"""Triage ablation (8.3): what page triage saves over reading whole filings, and what it loses.

    python -m corpgraph.evals.ablation [--split dev|test|all] [--only ID ...]
                                       [--phases plan,triage,docling,answers,report]
                                       [--plans results/eval-<run>.json]

For every dataset question whose answer is on a labelled PDF page, the labelled filing is GIVEN
(filing selection is measured in 8.2) and each arm chooses the pages the answer model sees:

    full        Docling reads every page; the same keyword scoring as triage then picks the pages
    outline     bookmarks / contents page only (since the ablation's result, the contents page
                is used only in long documents; see qa/triage.py)
    text_layer  keyword scan of pages with a text layer only
    fast_ocr    fast OCR keyword scan only
    chain       outline, then text layer, then fast OCR (what the pipeline does)
    labelled    NOT a strategy: the labelled pages, the ceiling for the answer step

then the chosen pages go through the pipeline's own evidence budget and answer step.

Timing. A question's processing time is the triage OCR it needs plus Docling on the pages it
chose (`full`: Docling on the whole filing). Each page is OCR'd once and its duration saved, and
every arm is charged that duration for each page it reads, so arms are compared on the same text at
the same cost. Docling is timed for real, from an empty page cache, once per distinct set of pages.
Model loading is excluded. The answer step takes seconds and is not part of processing time.

Everything is saved under `<cache_dir>/ablation` as it is made, so a stopped run (hours of OCR, or
a spent model quota) continues where it was. `report` can be run at any time; it writes
`results/ablation-<time>.json`, which holds no page text.

The rule for choosing the default is in `choose_default`, fixed before the first run: it looks at
the `dev` split only, and `test` is only reported.
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import statistics
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from corpgraph.ch import CompaniesHouseClient
from corpgraph.config import get_settings
from corpgraph.evals.dataset import load_dataset
from corpgraph.evals.judge import judge_answer
from corpgraph.evals.metrics import answer_as_shown, needs_judge, score_case, wilson
from corpgraph.evals.run import EVAL_TODAY, MODEL_TRIES, MODEL_WAIT, RESULTS, git_commit
from corpgraph.filings import DocumentStore, fetch_filing, fetch_filing_document
from corpgraph.filings.inventory import (
    CONTENTS_SCAN_PAGES,
    inventory_pdf,
    parse_contents_page,
    parse_scanned_contents,
)
from corpgraph.llm import LLM, LLMError, get_llm
from corpgraph.models.answer import Answer
from corpgraph.models.dataset import DatasetCase
from corpgraph.models.evalrun import ExtractedText, JudgeVerdict, Observed, TriageTrail
from corpgraph.models.extract import ExtractedPage
from corpgraph.models.qa import QuestionPlan, SelectedFiling
from corpgraph.models.triage import TriageOutcome
from corpgraph.qa import ocr as ocr_module
from corpgraph.qa import targets as targets_module
from corpgraph.qa import triage as triage_module
from corpgraph.qa.answer import answer_from_pages, build_sources
from corpgraph.qa.extract import DoclingExtractor, PageExtractor, PageStore, extract_pages
from corpgraph.qa.ocr import HEADER_FRACTION, OCR_SCALE, OcrEngine, default_engine
from corpgraph.qa.planner import plan_question
from corpgraph.qa.targets import TriageTarget, score_page, target_for
from corpgraph.qa.triage import (
    CONTENTS_OCR_PAGES,
    OcrStrategy,
    OutlineStrategy,
    TextLayerStrategy,
    triage_pdf,
    with_neighbours,
)
from corpgraph.tracing import configure_tracing, traced_step

# Arms that are strategies and can be chosen as the default; `labelled` is only the ceiling.
STRATEGY_ARMS = ("full", "outline", "text_layer", "fast_ocr", "chain")
TRIAGE_ARMS = ("outline", "text_layer", "fast_ocr", "chain")
CEILING = "labelled"
ARMS = (*STRATEGY_ARMS, CEILING)
PHASES = ("plan", "triage", "docling", "answers", "report")
# As in the pipeline: the best candidates and the page either side of each.
TOP_PAGES = 3
NEIGHBOURS = 1
# The `full` arm looks for the contents page (to leave it unscored) further into a long document.
LONG_DOCUMENT_PAGES = 30
# After this many questions in a row with no model, stop asking (a daily quota is spent).
GIVE_UP_AFTER = 3


# -- saved work -----------------------------------------------------------------------------------


class JsonStore:
    """A dict in a JSON file, written out whole after every change (to a temporary file first, so
    an interrupted write cannot leave half a file)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._data: dict = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def get(self, key: str):  # type: ignore[no-untyped-def]
        return self._data.get(key)

    def put(self, key: str, value: object) -> None:
        self._data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, self.path)


class SavedOcr:
    """The `OcrCache` of one document, on disk."""

    def __init__(self, store: JsonStore) -> None:
        self._store = store

    def get(self, kind: str, page: int) -> tuple[str, float] | None:
        saved = self._store.get(f"{kind}:{page}")
        return None if saved is None else (saved[0], saved[1])

    def put(self, kind: str, page: int, text: str, seconds: float) -> None:
        self._store.put(f"{kind}:{page}", [text, seconds])


def digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:24]


def triage_code_version() -> str:
    """Changes when the code that picks pages changes, so saved triage results are not reused."""
    sources = [
        Path(m.__file__).read_text(encoding="utf-8")  # type: ignore[arg-type]
        for m in (triage_module, targets_module, ocr_module)
    ]
    return digest(*sources)[:12]


@dataclass
class Saved:
    """Where each kind of work is kept."""

    root: Path

    def __post_init__(self) -> None:
        self.plans = JsonStore(self.root / "plans.json")
        self.triage = JsonStore(self.root / f"triage-{triage_code_version()}.json")
        self.answers = JsonStore(self.root / "answers.json")
        self.judgements = JsonStore(self.root / "judgements.json")
        self.selective = JsonStore(self.root / "selective.json")
        self._ocr: dict[str, SavedOcr] = {}

    def ocr(self, document_id: str) -> SavedOcr:
        if document_id not in self._ocr:
            name = digest(document_id, str(OCR_SCALE), str(HEADER_FRACTION))
            self._ocr[document_id] = SavedOcr(JsonStore(self.root / "ocr" / f"{name}.json"))
        return self._ocr[document_id]

    def full(self, document_id: str, extractor: str) -> JsonStore:
        return JsonStore(self.root / "full" / f"{digest(document_id, extractor)}.json")


# -- the questions --------------------------------------------------------------------------------


@dataclass
class Document:
    """The labelled filing of a question, ready to read."""

    path: Path
    document_id: str
    page_count: int
    selected: SelectedFiling


@dataclass
class Question:
    case: DatasetCase
    transaction_id: str
    gold: list[int]
    plan: QuestionPlan | None = None
    document: Document | None = None

    @property
    def target(self) -> TriageTarget | None:
        return None if self.plan is None else target_for(self.plan)

    @property
    def target_key(self) -> str:
        """Questions with the same key ask triage for the same thing."""
        assert self.plan is not None
        return f"{self.plan.intent}|{self.plan.metric}|{self.plan.ownership_focus}"


def ablation_questions(
    cases: list[DatasetCase], split: str = "all", only: list[str] | None = None
) -> list[Question]:
    """The answered questions whose label names a PDF page."""
    found = []
    for case in cases:
        if case.expected_status != "answered" or not case.pages:
            continue
        if (split != "all" and case.split != split) or (only and case.id not in only):
            continue
        transaction_id, pages = next(iter(case.pages.items()))
        found.append(Question(case, transaction_id, sorted(pages)))
    return found


async def load_documents(
    client: CompaniesHouseClient, store: DocumentStore, questions: list[Question]
) -> None:
    loaded: dict[str, Document] = {}
    for q in questions:
        tid = q.transaction_id
        if tid not in loaded:
            number = q.case.company_number
            filing = await fetch_filing(client, number, tid)
            found = await fetch_filing_document(client, number, tid)
            path = await store.get(client, found.document, "pdf")
            made_up = next(e.made_up_date for e in q.case.evidence if e.transaction_id == tid)
            loaded[tid] = Document(
                path=path,
                document_id=found.document.document_id,
                page_count=inventory_pdf(path).page_count,
                selected=SelectedFiling(
                    rank=1,
                    filing=filing,
                    as_at=date.fromisoformat(made_up),  # type: ignore[arg-type]
                    reason="the labelled filing",
                ),
            )
        q.document = loaded[tid]


# -- phase 1: plans -------------------------------------------------------------------------------


def seed_plans(report: dict) -> dict[str, dict]:
    """Case id -> plan, from a saved 8.2 report."""
    plans = {}
    for case in report["cases"]:
        answer = case["observed"].get("answer")
        if answer and answer.get("plan"):
            plans[case["id"]] = answer["plan"]
    return plans


async def run_plans(
    questions: list[Question], saved: Saved, llm: LLM, seeds: dict[str, dict]
) -> None:
    """One plan per question, kept: every arm must be asked for the same thing."""
    for q in questions:
        if q.case.id not in saved.plans:
            if q.case.id in seeds:
                saved.plans.put(q.case.id, seeds[q.case.id])
                continue
            reply = await _wait_for_model(
                lambda q=q: plan_question(q.case.question, today=EVAL_TODAY, llm=llm)
            )
            if reply is None:
                print(f"  {q.case.id}: no plan (models unavailable)", flush=True)
                continue
            saved.plans.put(q.case.id, reply.data.model_dump(mode="json"))
            print(f"  planned {q.case.id}", flush=True)


def apply_plans(questions: list[Question], saved: Saved) -> list[str]:
    """Give each question its saved plan. Returns the ids that cannot be triaged: no plan, or a
    plan with nothing to look for (a planner miss, which is not triage's)."""
    unusable = []
    for q in questions:
        raw = saved.plans.get(q.case.id)
        q.plan = None if raw is None else QuestionPlan.model_validate(raw)
        if q.target is None:
            unusable.append(q.case.id)
    return unusable


async def _wait_for_model(call: Callable):  # type: ignore[no-untyped-def]
    for attempt in range(1, MODEL_TRIES + 1):
        try:
            return await call()
        except LLMError as exc:
            if attempt == MODEL_TRIES:
                print(f"   {str(exc)[:200]}", flush=True)
                return None
            print(f"   models busy (try {attempt}); waiting {MODEL_WAIT:g}s", flush=True)
            await asyncio.sleep(MODEL_WAIT)
    return None


# -- phase 2: triage ------------------------------------------------------------------------------


def arm_strategies(arm: str):  # type: ignore[no-untyped-def]
    """The strategy list of a triage arm; None is the pipeline's chain."""
    return {
        "outline": [OutlineStrategy()],
        "text_layer": [TextLayerStrategy()],
        "fast_ocr": [OcrStrategy()],
        "chain": None,
    }[arm]


def triage_key(q: Question, arm: str) -> str:
    assert q.document is not None
    return f"{q.document.document_id}|{q.target_key}|{arm}"


def run_triage(questions: list[Question], saved: Saved, engine: OcrEngine) -> None:
    """Every triage arm for every distinct (filing, target)."""
    for q in questions:
        assert q.document is not None and q.target is not None
        for arm in TRIAGE_ARMS:
            key = triage_key(q, arm)
            if key in saved.triage:
                continue
            outcome = triage_pdf(
                q.document.path,
                q.target,
                engine=engine,
                strategies=arm_strategies(arm),
                top_pages=TOP_PAGES,
                neighbours=NEIGHBOURS,
                ocr_cache=saved.ocr(q.document.document_id),
            )
            saved.triage.put(key, outcome.model_dump(mode="json"))
            print(
                f"  {q.case.id} [{arm}] pages {outcome.pages} "
                f"({len(outcome.ocr_pages)} OCR'd + {len(outcome.header_pages)} strips, "
                f"{outcome.ocr_seconds:.0f}s)",
                flush=True,
            )


# -- phase 3: Docling -----------------------------------------------------------------------------


def convert(
    path: Path, document_id: str, pages: list[int], extractor: PageExtractor
) -> dict[str, object]:
    """Docling on `pages` from an empty cache, as the pipeline calls it, with what it cost."""
    store = PageStore(":memory:")
    try:
        result = extract_pages(
            path, document_id, pages, extractor=extractor, store=store, max_pages=len(pages)
        )
    finally:
        store.close()
    return {
        "pages": {str(p.page): p.markdown for p in result.pages},
        "seconds": result.convert_seconds,
        "missing": result.missing_pages,
    }


def pages_key(document_id: str, extractor: str, pages: list[int]) -> str:
    return f"{document_id}|{extractor}|{','.join(map(str, sorted(pages)))}"


def run_docling(questions: list[Question], saved: Saved, extractor: PageExtractor) -> None:
    """The whole of every filing (the `full` arm), then each distinct set of pages a triage arm
    chose, each timed on its own."""
    documents = {q.document.document_id: q.document for q in questions if q.document}
    for number, (document_id, document) in enumerate(documents.items(), start=1):
        store = saved.full(document_id, extractor.name)
        if "pages" in store:
            continue
        print(
            f"  full Docling {number}/{len(documents)}: {document.page_count} pages ...",
            flush=True,
        )
        done = convert(
            document.path, document_id, list(range(1, document.page_count + 1)), extractor
        )
        # "pages" last: its presence marks the filing as finished.
        store.put("seconds", done["seconds"])
        store.put("missing", done["missing"])
        store.put("pages", done["pages"])
        print(f"    {done['seconds']:.0f}s", flush=True)

    for q in questions:
        assert q.document is not None
        for arm in TRIAGE_ARMS:
            outcome = saved.triage.get(triage_key(q, arm))
            if not outcome or not outcome["pages"]:
                continue
            key = pages_key(q.document.document_id, extractor.name, outcome["pages"])
            if key in saved.selective:
                continue
            done = convert(q.document.path, q.document.document_id, outcome["pages"], extractor)
            saved.selective.put(key, done)
            print(f"  {q.case.id} [{arm}] Docling {outcome['pages']}: {done['seconds']:.0f}s")
            sys.stdout.flush()


# -- what each arm chose ------------------------------------------------------------------------


def rank_full_text(texts: dict[int, str], target: TriageTarget, page_count: int) -> list[int]:
    """The `full` arm's page ranking: triage's keyword score over Docling's text of every page,
    best first. Like triage it does not score the contents page, found among the first pages."""
    cleaned = {n: re.sub(r"<!--.*?-->", "", t, flags=re.DOTALL) for n, t in texts.items()}
    window = CONTENTS_OCR_PAGES if page_count >= LONG_DOCUMENT_PAGES else CONTENTS_SCAN_PAGES
    titles = (*target.titles, *target.generic_titles)
    contents = next(
        (
            n
            for n in range(1, min(window, page_count) + 1)
            if parse_contents_page(n, cleaned.get(n, ""))
            or parse_scanned_contents(n, cleaned.get(n, ""), titles)
        ),
        None,
    )
    scored = [
        (score, n)
        for n, t in cleaned.items()
        if n != contents and (score := score_page(t, target)[0])
    ]
    return [n for _, n in sorted(scored, key=lambda s: (-s[0], s[1]))]


@dataclass
class Choice:
    """What one arm did for one question, before the answer step."""

    pages: list[int]  # sent to the answer step
    ranked: list[int]  # the arm's candidates, best first
    texts: dict[int, str]  # Docling's text of `pages`
    processed: int  # pages Docling read
    triage_seconds: float
    docling_seconds: float | None  # None for the ceiling, which is not a strategy
    ocr_pages: int = 0
    strips: int = 0
    chosen_by: str | None = None

    @property
    def seconds(self) -> float | None:
        if self.docling_seconds is None:
            return None
        return round(self.triage_seconds + self.docling_seconds, 2)


def choice_for(q: Question, arm: str, saved: Saved, extractor: str) -> Choice | None:
    """What `arm` chose for `q`, from the saved work; None while that work is not done."""
    assert q.document is not None and q.target is not None
    document = q.document
    full = saved.full(document.document_id, extractor)

    def texts_from(source: dict, pages: list[int]) -> dict[int, str]:
        return {p: source[str(p)] for p in pages if str(p) in source}

    if arm in ("full", CEILING):
        if "pages" not in full:
            return None
        everything = full.get("pages")
        if arm == CEILING:
            ranked = q.gold
        else:
            every_page = {int(n): t for n, t in everything.items()}
            ranked = rank_full_text(every_page, q.target, document.page_count)[:10]
        top = ranked if arm == CEILING else ranked[:TOP_PAGES]
        pages = with_neighbours(top, document.page_count, NEIGHBOURS)
        whole = arm == "full"
        return Choice(
            pages=pages,
            ranked=ranked,
            texts=texts_from(everything, pages),
            processed=document.page_count if whole else len(pages),
            triage_seconds=0.0,
            docling_seconds=full.get("seconds") if whole else None,
        )

    raw = saved.triage.get(triage_key(q, arm))
    if raw is None:
        return None
    outcome = TriageOutcome.model_validate(raw)
    done = {"pages": {}, "seconds": 0.0}
    if outcome.pages:
        done = saved.selective.get(pages_key(document.document_id, extractor, outcome.pages))
        if done is None:
            return None
    return Choice(
        pages=outcome.pages,
        ranked=[c.page for c in outcome.candidates],
        texts=texts_from(done["pages"], outcome.pages),
        processed=len(outcome.pages),
        triage_seconds=outcome.ocr_seconds,
        docling_seconds=done["seconds"],
        ocr_pages=len(outcome.ocr_pages),
        strips=len(outcome.header_pages),
        chosen_by=outcome.chosen_by,
    )


# -- phase 4: answers ---------------------------------------------------------------------------


def sources_for(q: Question, choice: Choice):  # type: ignore[no-untyped-def]
    """The evidence the answer step would be shown: the pipeline's own cleaning and budget."""
    assert q.document is not None
    extracted = [ExtractedPage(page=p, markdown=t) for p, t in sorted(choice.texts.items())]
    return build_sources(q.document.selected, q.document.document_id, extracted, choice.ranked)


def answer_key(q: Question, sources) -> str:  # type: ignore[no-untyped-def]
    """The same question over the same evidence is asked once, whichever arm chose it, so two
    arms differ in their answers only when they differ in their pages."""
    assert q.plan is not None
    evidence = json.dumps([[s.id, s.label, s.page, s.text] for s in sources], ensure_ascii=False)
    return digest(q.case.question, q.plan.model_dump_json(), evidence)


@traced_step("ablation-answer", process_inputs=lambda inputs: {"case_id": inputs["case_id"]})
async def _traced_answer(case_id: str, run):  # type: ignore[no-untyped-def]
    return await run()


async def run_answers(questions: list[Question], saved: Saved, llm: LLM, extractor: str) -> bool:
    """Answer and judge every arm's evidence. False when it stopped because no model would
    answer: run the phase again later and it continues."""
    misses = 0
    for number, q in enumerate(questions, start=1):
        print(f"  [{number}/{len(questions)}] {q.case.id}", flush=True)
        for arm in ARMS:
            choice = choice_for(q, arm, saved, extractor)
            if choice is None:
                continue
            sources = sources_for(q, choice)
            if not sources:
                continue
            key = answer_key(q, sources)
            if key not in saved.answers:

                async def ask(q=q, sources=sources):  # type: ignore[no-untyped-def]
                    return await _wait_for_model(
                        lambda: answer_from_pages(q.case.question, q.plan, sources, llm=llm)
                    )

                reply = await _traced_answer(q.case.id, ask)
                if reply is None:
                    misses += 1
                    if misses >= GIVE_UP_AFTER:
                        print("  no model is answering (a daily quota?); stopping this phase")
                        return False
                    continue
                misses = 0
                saved.answers.put(
                    key,
                    {
                        "answer": reply.answer.model_dump(mode="json"),
                        "model": reply.call.model if reply.call else None,
                    },
                )
            await _judge(
                q, choice, Answer.model_validate(saved.answers.get(key)["answer"]), saved, llm
            )
    return True


def observed_for(q: Question, choice: Choice, answer: Answer) -> Observed:
    tid = q.transaction_id
    return Observed(
        answer=answer,
        route="filings",
        selected=[tid],
        triage=[TriageTrail(transaction_id=tid, pages=choice.pages, ranked=choice.ranked)],
        extracted=[
            ExtractedText(transaction_id=tid, page=p, text=t) for p, t in choice.texts.items()
        ],
    )


def judge_key(q: Question, answer: Answer) -> str:
    return digest(q.case.id, answer_as_shown(answer))


async def _judge(q: Question, choice: Choice, answer: Answer, saved: Saved, llm: LLM) -> None:
    if judge_key(q, answer) in saved.judgements:
        return
    if not needs_judge(q.case, observed_for(q, choice, answer)):
        return
    verdict = await _wait_for_model(lambda: judge_answer(llm, q.case, answer_as_shown(answer)))
    if verdict is not None:
        saved.judgements.put(judge_key(q, answer), verdict.model_dump())


# -- phase 5: the report ------------------------------------------------------------------------


def row_for(q: Question, arm: str, saved: Saved, extractor: str) -> dict | None:
    """One question under one arm; None while its pages are not ready. `status` and `correct`
    stay None while it has no answer (or the judge it needs has not spoken)."""
    choice = choice_for(q, arm, saved, extractor)
    if choice is None:
        return None
    row: dict = {
        "id": q.case.id,
        "split": q.case.split,
        "arm": arm,
        "filing": q.transaction_id,
        "gold_pages": q.gold,
        "pages": choice.pages,
        "ranked": choice.ranked,
        "chosen_by": choice.chosen_by,
        "hit": bool(set(choice.pages) & set(q.gold)),
        "ranked_first": bool(choice.ranked) and choice.ranked[0] in q.gold,
        "pages_processed": choice.processed,
        "ocr_pages": choice.ocr_pages,
        "header_strips": choice.strips,
        "triage_seconds": round(choice.triage_seconds, 2),
        "docling_seconds": choice.docling_seconds,
        "seconds": choice.seconds,
        "status": None,
        "correct": None,
        "citation": None,
        "answer": None,
        "model": None,
    }
    sources = sources_for(q, choice)
    if sources:
        saved_answer = saved.answers.get(answer_key(q, sources))
        if saved_answer is None:
            return row
        answer = Answer.model_validate(saved_answer["answer"])
        model = saved_answer["model"]
    else:
        assert q.plan is not None
        answer = Answer(status="not_found", text="No page was chosen to read.", plan=q.plan)
        model = None
    observed = observed_for(q, choice, answer)
    verdict = saved.judgements.get(judge_key(q, answer))
    judge = None if verdict is None else JudgeVerdict.model_validate(verdict)
    if judge is None and needs_judge(q.case, observed):
        return row
    score = score_case(q.case, observed, judge=judge)
    row.update(
        status=answer.status,
        correct=bool(score.correct.ok),
        citation=bool(score.citation.ok),
        answer=answer.text,
        model=model,
    )
    return row


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 1) if values else None


def summarise_arm(rows: list[dict]) -> dict:
    """One arm over one split."""
    n = len(rows)
    answered = [r for r in rows if r["correct"] is not None]
    timed = [r for r in rows if r["seconds"] is not None]
    hits = sum(r["hit"] for r in rows)
    correct = sum(r["correct"] for r in answered)
    return {
        "n": n,
        "hits": hits,
        "recall_ci95": list(wilson(hits, n)),
        "ranked_first": sum(r["ranked_first"] for r in rows),
        "answered_n": len(answered),
        "correct": correct,
        "correct_ci95": list(wilson(correct, len(answered))),
        # Correct AND cited to the labelled page.
        "passed": sum(bool(r["correct"] and r["citation"]) for r in answered),
        # The worst miss: a wrong answer the reader is shown as an answer.
        "wrong_shown": sum(r["status"] == "answered" and not r["correct"] for r in answered),
        "median_seconds": _median([r["seconds"] for r in timed]),
        "sum_seconds": round(sum(r["seconds"] for r in timed), 1) if timed else None,
        "median_triage_seconds": _median([r["triage_seconds"] for r in timed]),
        "median_docling_seconds": _median([r["docling_seconds"] for r in timed]),
        "median_ocr_pages": _median([r["ocr_pages"] for r in rows]),
        "median_header_strips": _median([r["header_strips"] for r in rows]),
        "median_docling_pages": _median([r["pages_processed"] for r in rows]),
    }


def summarise(rows: list[dict]) -> dict:
    """Split -> arm -> summary, with an "all" split."""
    splits = sorted({r["split"] for r in rows})
    out = {}
    for split in [*splits, "all"] if len(splits) > 1 else splits:
        chosen = [r for r in rows if split == "all" or r["split"] == split]
        out[split] = {
            arm: summarise_arm([r for r in chosen if r["arm"] == arm])
            for arm in ARMS
            if any(r["arm"] == arm for r in chosen)
        }
    return out


def choose_default(dev: dict, expected: int) -> dict:
    """The rule for the default, fixed before the first run, applied to the `dev` split:

    1. keep the strategies within one question of the best page recall;
    2. of those, keep those within one question of the most correct answers;
    3. of those, take the lowest median processing time.

    No choice while any strategy lacks a result for any of the `expected` dev questions.
    """
    arms = {a: dev.get(a) for a in STRATEGY_ARMS}
    incomplete = [
        a
        for a, s in arms.items()
        if s is None or s["answered_n"] < expected or s["median_seconds"] is None
    ]
    if incomplete or not expected:
        return {"default": None, "why": f"incomplete: {', '.join(incomplete) or 'no dev cases'}"}
    best_recall = max(s["hits"] for s in arms.values())
    by_recall = [a for a, s in arms.items() if s["hits"] >= best_recall - 1]
    best_correct = max(arms[a]["correct"] for a in by_recall)
    by_correct = [a for a in by_recall if arms[a]["correct"] >= best_correct - 1]
    default = min(by_correct, key=lambda a: arms[a]["median_seconds"])
    return {
        "default": default,
        "why": f"recall within one of {best_recall}/{expected}: {', '.join(by_recall)}; "
        f"correct within one of {best_correct}: {', '.join(by_correct)}; "
        f"fastest median of those: {default} ({arms[default]['median_seconds']}s)",
    }


def processing_totals(questions: list[Question], saved: Saved, extractor: str) -> dict:
    """What each strategy costs in all if each result is made once and reused: `full` reads a
    filing once for every question on it; a triage arm works once per (filing, target)."""
    totals = {}
    for arm in STRATEGY_ARMS:
        seen: dict[str, float] = {}
        for q in questions:
            assert q.document is not None
            choice = choice_for(q, arm, saved, extractor)
            if choice is None or choice.seconds is None:
                continue
            key = q.document.document_id if arm == "full" else triage_key(q, arm)
            seen[key] = choice.seconds
        totals[arm] = {"units": len(seen), "seconds": round(sum(seen.values()), 1)}
    return totals


def render_table(summary: dict) -> str:
    """The summary as Markdown tables, one per split."""
    blocks = []
    for split, arms in summary.items():
        lines = [
            f"**{split}**",
            "",
            "| Arm | Page recall | Ranked first | Correct | Wrong shown as answered | "
            "Correct and cited | Median time | Median pages OCR'd by triage (+ strips) | "
            "Median pages through Docling |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for arm, s in arms.items():
            answered = f"/{s['answered_n']}" if s["answered_n"] else "/0"
            seconds = "-" if s["median_seconds"] is None else f"{s['median_seconds']:g} s"
            lines.append(
                f"| {arm} | {s['hits']}/{s['n']} | {s['ranked_first']}/{s['n']} | "
                f"{s['correct']}{answered} | {s['wrong_shown']} | {s['passed']}{answered} | "
                f"{seconds} | {s['median_ocr_pages']:g} (+{s['median_header_strips']:g}) | "
                f"{s['median_docling_pages']:g} |"
            )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_report(
    questions: list[Question], unusable: list[str], saved: Saved, extractor: str, config: dict
) -> dict:
    rows = [
        row
        for q in questions
        for arm in ARMS
        if (row := row_for(q, arm, saved, extractor)) is not None
    ]
    summary = summarise(rows)
    expected_dev = sum(q.case.split == "dev" for q in questions)
    documents = {}
    triage = {}
    for q in questions:
        assert q.document is not None
        full = saved.full(q.document.document_id, extractor)
        documents[q.transaction_id] = {
            "company": q.case.company_name,
            "split": q.case.split,
            "pages": q.document.page_count,
            "full_docling_seconds": full.get("seconds"),
            "full_docling_missing_pages": full.get("missing"),
        }
        for arm in TRIAGE_ARMS:
            if (raw := saved.triage.get(triage_key(q, arm))) is not None:
                triage[f"{q.transaction_id}|{q.target_key}|{arm}"] = raw
    return {
        "config": config,
        "questions": len(questions),
        "unusable": unusable,
        "summary": summary,
        "decision": choose_default(summary.get("dev", {}), expected_dev),
        "processing_totals": processing_totals(questions, saved, extractor),
        "documents": documents,
        "rows": rows,
        "triage": triage,
    }


# -- command line ---------------------------------------------------------------------------------


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_tracing(settings)
    phases = args.phases.split(",")
    if unknown := set(phases) - set(PHASES):
        print(f"unknown phases: {', '.join(sorted(unknown))}")
        return 1
    questions = ablation_questions(load_dataset(), args.split, args.only)
    if not questions:
        print("no cases match")
        return 1
    saved = Saved(Path(settings.cache_dir) / "ablation")
    extractor = DoclingExtractor()
    llm = get_llm()
    print(f"{len(questions)} questions; phases {', '.join(phases)}", flush=True)

    async with CompaniesHouseClient.from_settings(settings) as client:
        await load_documents(
            client, DocumentStore(Path(settings.cache_dir) / "documents"), questions
        )

    if "plan" in phases:
        print("== plans", flush=True)
        seeds = {}
        for path in args.plans or []:
            seeds.update(seed_plans(json.loads(path.read_text(encoding="utf-8"))))
        await run_plans(questions, saved, llm, seeds)
    unusable = apply_plans(questions, saved)
    if unusable:
        print(f"left out (no usable plan): {', '.join(unusable)}", flush=True)
    questions = [q for q in questions if q.case.id not in unusable]

    if "triage" in phases:
        print("== triage", flush=True)
        engine = default_engine()
        if engine is None:
            print("OCR is not installed")
            return 1
        run_triage(questions, saved, engine)
    if "docling" in phases:
        print("== Docling", flush=True)
        extractor.warm_up()  # model loading is a one-off and charged to no arm
        run_docling(questions, saved, extractor)
    if "answers" in phases:
        print("== answers", flush=True)
        await run_answers(questions, saved, llm, extractor.name)
    if "report" in phases:
        config = {
            "split": args.split,
            "only": args.only,
            "git_commit": git_commit(),
            "triage_code": triage_code_version(),
            "extractor": extractor.name,
            "ocr_scale": OCR_SCALE,
            "today": EVAL_TODAY.isoformat(),
            "models": {a: llm.models_for(a) for a in ("fast", "smart")},
            "cpu_count": os.cpu_count(),
        }
        report = build_report(questions, unusable, saved, extractor.name, config)
        RESULTS.mkdir(exist_ok=True)
        target = RESULTS / f"ablation-{datetime.now():%Y%m%d-%H%M%S}.json"
        target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(render_table(report["summary"]))
        print(f"\nDefault (rule applied to dev): {report['decision']['why']}")
        print(f"Written to {target}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m corpgraph.evals.ablation")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--only", nargs="*", help="case ids")
    parser.add_argument("--phases", default=",".join(PHASES))
    parser.add_argument(
        "--plans", type=Path, nargs="*", help="saved 8.2 reports whose plans to reuse"
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
