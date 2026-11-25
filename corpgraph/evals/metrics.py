"""Score what the pipeline did against the dataset labels, one metric per stage (8.2).

Everything here is a pure function of a `DatasetCase` and an `Observed` trail, so it is tested
offline and a saved result file can be re-scored without running anything.

What each metric means (the denominator is the cases it applies to):

  planner_intent       the plan's intent is the one the question type implies.
  planner_answerable   the plan's `answerable_in_principle` is right (only where the label fixes it:
                       answered / not_in_filing need True, not_answerable needs False).
  planner_period       the plan's period matches the one year the question names, or "current" when
                       it says now/current. Questions that name no year are not scored.
  route                the route family is right: register route, filings route, or stopped
                       (planner or router declined) as the label's source says.
  selection            a labelled filing is among the filings chosen; selection_top1: the first.
  page_recall          a labelled page is among the pages sent to extraction; page_ranked_first:
                       triage's top-ranked page is a labelled page. Only for answers read off a PDF.
  extraction           the expected values are in the text extracted from the labelled page. Only
                       where that page was extracted, so it measures OCR + Docling, not page choice.
  status               the pipeline's verdict equals the labelled one.
  values               every expected string is in the answer (text and evidence lines; letters and
                       digits only).
  correct              end to end: the verdict is right (for a question that must be declined,
                       either decline) and, for an answer, the values are present or the LLM judge
                       says the answer says the same thing.
  citation             a verified citation of the right filing (and page) or register.
  refusal              an unanswerable question ends in the labelled refusal.
  false_refusal        an answerable question is not wrongly declined (ok = not declined).

A question *passes* when `correct` and `citation` both hold. `failure_stage` names the first stage
that failed on a question that did not pass.
"""

import math
import re
from collections import Counter
from collections.abc import Iterable

from corpgraph.models.answer import Answer
from corpgraph.models.dataset import DatasetCase
from corpgraph.models.evalrun import (
    STAGES,
    CaseResult,
    CaseScore,
    Check,
    FailureStage,
    JudgeVerdict,
    Observed,
    not_applicable,
)
from corpgraph.qa.targets import collapse

INTENT_FOR_TYPE = {
    "current_ownership": "ownership",
    "historical_ownership": "ownership",
    "financial_figure": "financial_figure",
    "officers_at_date": "officers",
    "status_event": "status_event",
}
REGISTER_ROUTES = {"psc_register", "ownership_chain", "officers", "company_profile"}
# A verdict that wrongly declines an answerable question.
DECLINED = {"not_answerable", "refused"}
YEAR = re.compile(r"\b(?:19|20)\d\d\b")
PRESENT = re.compile(r"\b(?:now|current|currently|today)\b", re.IGNORECASE)

METRICS = (
    "planner_intent",
    "planner_answerable",
    "planner_period",
    "route",
    "selection",
    "selection_top1",
    "page_recall",
    "page_ranked_first",
    "extraction",
    "status",
    "values",
    "correct",
    "citation",
    "refusal",
    "false_refusal",
)


def _check(ok: bool, detail: str = "") -> Check:
    return Check(applies=True, ok=ok, detail=detail)


def answer_as_shown(answer: Answer) -> str:
    """What a reader sees: the answer line and the evidence lines under it. A register answer
    puts its list of names in the evidence lines ("12 officers in office: ..."), so both count."""
    return "\n".join([answer.text, *answer.facts])


def _contains_all(needles: Iterable[str], text: str) -> tuple[bool, list[str]]:
    haystack = collapse(text)
    missing = [n for n in needles if collapse(n) not in haystack]
    return not missing, missing


# -- planner -------------------------------------------------------------------------------------


def _planner_checks(case: DatasetCase, observed: Observed) -> tuple[Check, Check, Check]:
    plan = observed.answer.plan if observed.answer else None
    if plan is None:
        gone = not_applicable("no plan (the pipeline failed before planning)")
        return gone, gone, gone

    expected_intent = INTENT_FOR_TYPE.get(case.type)
    if expected_intent is None:
        intent = not_applicable("unanswerable questions have no single intent")
    else:
        intent = _check(plan.intent == expected_intent, f"{plan.intent} (want {expected_intent})")

    if case.expected_status in ("answered", "not_in_filing"):
        answerable = _check(
            plan.answerable_in_principle, f"answerable={plan.answerable_in_principle}"
        )
    elif case.expected_status == "not_answerable":
        answerable = _check(
            not plan.answerable_in_principle, f"answerable={plan.answerable_in_principle}"
        )
    else:
        answerable = not_applicable("either the planner or the router may decline this")

    period = _period_check(case, plan)
    return intent, answerable, period


def _period_check(case: DatasetCase, plan) -> Check:  # type: ignore[no-untyped-def]
    if case.type == "unanswerable":
        return not_applicable("unanswerable")
    years = YEAR.findall(case.question)
    p = plan.period
    if len(years) == 1:
        want = int(years[0])
        got = p.year if p.kind == "year" else p.as_of.year if p.kind == "date" and p.as_of else None
        return _check(got == want, f"{p.kind} {got} (want {want})")
    if not years and PRESENT.search(case.question):
        return _check(p.kind == "current", f"{p.kind} (want current)")
    return not_applicable("the question does not fix a period")


# -- route, selection, pages -----------------------------------------------------------------------


def _route_check(case: DatasetCase, observed: Observed) -> Check:
    if observed.answer is None:
        return not_applicable("no answer")
    route = observed.route
    status = case.expected_status
    if status in ("not_answerable", "refused"):
        return _check(route in (None, "refused"), f"route {route} (want stopped or refused)")
    if case.expected_method == "register":
        return _check(route in REGISTER_ROUTES, f"route {route} (want a register route)")
    return _check(route == "filings", f"route {route} (want filings)")


def _gold_filings(case: DatasetCase) -> list[str]:
    return sorted({e.transaction_id for e in case.evidence if e.transaction_id})


def _reads_filings(case: DatasetCase) -> bool:
    """The label sends the pipeline to a filing (as opposed to a register or a refusal)."""
    return bool(_gold_filings(case)) and case.expected_status in ("answered", "not_in_filing")


def _selection_checks(case: DatasetCase, observed: Observed) -> tuple[Check, Check]:
    if observed.answer is None or not _reads_filings(case):
        gone = not_applicable("no filing is labelled for this question")
        return gone, gone
    gold = set(_gold_filings(case))
    chosen = observed.selected
    hit = bool(gold & set(chosen))
    detail = f"chose {len(chosen)}, gold {sorted(gold)}"
    return _check(hit, detail), _check(bool(chosen) and chosen[0] in gold, detail)


def _page_checks(case: DatasetCase, observed: Observed) -> tuple[Check, Check]:
    gold = case.pages
    if (
        observed.answer is None
        or case.expected_status != "answered"
        or case.expected_method != "pdf"
        or not gold
    ):
        gone = not_applicable("the answer is not read off a PDF page")
        return gone, gone
    trails = {t.transaction_id: t for t in observed.triage}
    sent = [
        (tid, p) for tid, t in trails.items() for p in t.pages if tid in gold and p in gold[tid]
    ]
    first = [
        tid for tid, t in trails.items() if tid in gold and t.ranked and t.ranked[0] in gold[tid]
    ]
    detail = (
        "the labelled filing was not triaged"
        if not (set(trails) & set(gold))
        else f"gold pages {gold}, sent {sorted((tid, t.pages) for tid, t in trails.items())}"
    )
    return _check(bool(sent), detail), _check(bool(first), detail)


def _extraction_check(case: DatasetCase, observed: Observed) -> Check:
    gold = case.pages
    if (
        observed.answer is None
        or case.expected_status != "answered"
        or case.expected_method != "pdf"
        or not gold
        or not case.expected_values
    ):
        return not_applicable("nothing was labelled on a page")
    texts = [
        e.text
        for e in observed.extracted
        if e.transaction_id in gold and e.page in gold[e.transaction_id]
    ]
    if not texts:
        return not_applicable("the labelled page was not extracted (a page-selection miss)")
    ok, missing = _contains_all(case.expected_values, "\n".join(texts))
    return _check(ok, f"missing from the page text: {missing}" if missing else "")


# -- the answer ----------------------------------------------------------------------------------


def _citation_check(case: DatasetCase, observed: Observed) -> Check:
    answer = observed.answer
    if answer is None or case.expected_status not in ("answered", "not_in_filing"):
        return not_applicable("no citation is expected")
    if answer.status not in ("answered", "not_in_filing"):
        return _check(False, f"status {answer.status}: nothing to cite")
    verified = [c for c in answer.citations if c.verified]
    gold_ids = set(_gold_filings(case))
    gold_pages = case.pages
    if gold_ids:
        for c in verified:
            if c.transaction_id not in gold_ids:
                continue
            if c.kind == "ixbrl" or not gold_pages.get(c.transaction_id):
                return _check(True, c.label)
            if c.kind == "page" and c.page in gold_pages[c.transaction_id]:
                return _check(True, c.label)
        cited = [(c.transaction_id, c.kind, c.page) for c in verified]
        return _check(False, f"gold {sorted(gold_ids)} {gold_pages}; cited {cited}")
    return _check(
        any(c.kind == "register" for c in verified), f"{len(verified)} verified citations"
    )


def needs_judge(case: DatasetCase, observed: Observed) -> bool:
    """The verdict is right but the expected strings are not all in the text: it may still be
    right in other words (a date as '4 March 2019'), so a model is asked, once."""
    answer = observed.answer
    if answer is None or case.expected_status != "answered" or answer.status != "answered":
        return False
    ok, _ = _contains_all(case.expected_values, answer_as_shown(answer))
    return not ok


def score_case(
    case: DatasetCase, observed: Observed, judge: JudgeVerdict | None = None
) -> CaseScore:
    answer = observed.answer
    intent, answerable, period = _planner_checks(case, observed)
    selection, top1 = _selection_checks(case, observed)
    recall, ranked_first = _page_checks(case, observed)
    extraction = _extraction_check(case, observed)

    if answer is None:
        status = _check(False, observed.error or "no answer")
        values = not_applicable("no answer")
        correct = _check(False, observed.error or "no answer")
        refusal = _check(False, "no answer") if case.type == "unanswerable" else not_applicable()
        false_refusal = not_applicable("no answer")
    else:
        status = _check(
            answer.status == case.expected_status,
            f"{answer.status} (want {case.expected_status})",
        )
        if case.expected_values:
            ok, missing = _contains_all(case.expected_values, answer_as_shown(answer))
            values = _check(ok, f"missing: {missing}" if missing else "")
        else:
            values = not_applicable("no expected strings")
        # not_answerable (the planner declines) and refused (the router declines) look the same to
        # a reader, so for a question that must be declined either one is right end to end;
        # `status` and `refusal` still ask for the exact one.
        declined = case.expected_status in DECLINED and answer.status in DECLINED
        if not status.ok and not declined:
            correct = _check(False, status.detail)
        elif case.expected_status != "answered":
            correct = _check(True, "declined" if declined else "the right verdict")
        elif values.ok:
            correct = _check(True, "the verdict and every expected string")
        elif judge is not None:
            correct = _check(judge.correct, f"judge: {judge.reason}")
        else:
            correct = _check(False, f"{values.detail} (no judge)")
        refusal = (
            _check(bool(status.ok), status.detail)
            if case.type == "unanswerable"
            else not_applicable()
        )
        false_refusal = (
            _check(answer.status not in DECLINED, f"status {answer.status}")
            if case.expected_status == "answered"
            else not_applicable()
        )

    citation = _citation_check(case, observed)
    score = CaseScore(
        planner_intent=intent,
        planner_answerable=answerable,
        planner_period=period,
        route=_route_check(case, observed),
        selection=selection,
        selection_top1=top1,
        page_recall=recall,
        page_ranked_first=ranked_first,
        extraction=extraction,
        status=status,
        values=values,
        correct=correct,
        citation=citation,
        refusal=refusal,
        false_refusal=false_refusal,
        judge=judge,
    )
    score.failure_stage = failure_stage(score, observed)
    return score


def passed(score: CaseScore) -> bool:
    """End to end: the right answer and, where one is expected, the right place cited."""
    return bool(score.correct.ok) and (not score.citation.applies or bool(score.citation.ok))


def failure_stage(score: CaseScore, observed: Observed) -> FailureStage | None:
    """The first stage, in pipeline order, whose check failed; None for a question that passed."""
    if passed(score):
        return None
    if observed.answer is None:
        return "error"

    def failed(*checks: Check) -> bool:
        return any(c.applies and c.ok is False for c in checks)

    if failed(score.planner_intent, score.planner_answerable, score.planner_period):
        return "planner"
    if failed(score.route):
        return "route"
    if failed(score.selection):
        return "selection"
    if failed(score.page_recall):
        return "page_selection"
    if failed(score.extraction):
        return "extraction"
    if failed(score.status, score.correct):
        return "answer"
    return "citation"


# -- the summary ---------------------------------------------------------------------------------


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a rate of `hits` in `n`: with 5-40 cases, the rate alone says too much."""
    if n == 0:
        return 0.0, 0.0
    p = hits / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


def rate(results: list[CaseResult], metric: str) -> dict:
    checks = [getattr(r.score, metric) for r in results]
    applicable = [c for c in checks if c.applies]
    hits = sum(1 for c in applicable if c.ok)
    low, high = wilson(hits, len(applicable))
    return {
        "n": len(applicable),
        "hits": hits,
        "rate": round(hits / len(applicable), 4) if applicable else None,
        "ci95": [low, high] if applicable else None,
    }


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 2)


def summarise(results: list[CaseResult]) -> dict:
    """Every metric over the whole run, then the end-to-end rate by question type, answer method,
    and split, then latency, cost and where the failures were."""
    metrics = {m: rate(results, m) for m in METRICS}
    passing = [r for r in results if passed(r.score)]

    def breakdown(key) -> dict:  # type: ignore[no-untyped-def]
        groups: dict[str, list[CaseResult]] = {}
        for r in results:
            groups.setdefault(str(key(r)), []).append(r)
        return {
            name: {"n": len(rs), "passed": sum(1 for r in rs if passed(r.score))}
            for name, rs in sorted(groups.items())
        }

    answered = [r.observed for r in results if r.observed.answer is not None]
    seconds = [o.seconds for o in answered]
    step_times: dict[str, list[float]] = {}
    for o in answered:
        assert o.answer is not None
        for step, value in o.answer.timings.items():
            step_times.setdefault(step, []).append(value)
    calls = [c for o in answered if o.answer for c in o.answer.llm_calls]
    priced = [c.cost_usd for c in calls if c.cost_usd is not None]
    unanswerable = [r for r in results if r.type == "unanswerable" and r.observed.answer]
    return {
        "cases": len(results),
        "passed": len(passing),
        "pass_rate": round(len(passing) / len(results), 4) if results else None,
        "pass_ci95": list(wilson(len(passing), len(results))) if results else None,
        "errors": sum(1 for r in results if r.observed.answer is None),
        "metrics": metrics,
        "by_type": breakdown(lambda r: r.type),
        "by_method": breakdown(lambda r: r.expected_method or r.expected_status),
        "by_split": breakdown(lambda r: r.split),
        "failure_stages": {
            s: n
            for s, n in ((s, Counter(r.score.failure_stage for r in results)[s]) for s in STAGES)
            if n
        },
        # An unanswerable question that got an invented answer: the worst kind of miss.
        "hallucinated": sum(1 for r in unanswerable if r.observed.answer.status == "answered"),  # type: ignore[union-attr]
        "judge_calls": sum(1 for r in results if r.score.judge is not None),
        "latency_seconds": {
            "p50": _percentile(seconds, 0.5),
            "p90": _percentile(seconds, 0.9),
            "max": round(max(seconds), 2) if seconds else None,
            "total": round(sum(seconds), 1),
            "by_step_p50": {s: _percentile(v, 0.5) for s, v in sorted(step_times.items())},
        },
        "llm": {
            "calls": len(calls),
            "prompt_tokens": sum(c.prompt_tokens for c in calls),
            "completion_tokens": sum(c.completion_tokens for c in calls),
            # LiteLLM has no list price for several free-tier models: `priced_calls` says how
            # many calls the total covers.
            "cost_usd": round(sum(priced), 6) if priced else None,
            "priced_calls": len(priced),
            "models": dict(Counter(c.model for c in calls)),
        },
        "model_retries": sum(o.model_retries for o in answered),
    }
