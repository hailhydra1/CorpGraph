"""Answer a financial-figure question from a filing's iXBRL tags, without OCR (6.4).

The planner names the metric (turnover, net assets, ...); this module knows which taxonomy
concepts hold it, takes the company's own value (not a share class's or a component of equity's)
for each period in the file, and says whether the figure is there.

Three outcomes (models/ixbrl.py FigureResult.status):

* found          the tagged values, current period and the comparative one;
* not_in_filing  the filing itself says it is absent (dormant company, or the directors chose not
                 to deliver a profit and loss account), so reading the PDF would find nothing;
* not_tagged     the tags do not give it: read the PDF (6.2/6.3).

Nothing is derived: a figure is reported only if the filing tags exactly that concept, so "total
assets" of a UK company, which UK balance sheets do not state (they state total assets *less
current liabilities*), is not_tagged rather than a sum of other tags.
"""

import asyncio
import re
from dataclasses import dataclass
from datetime import date

from corpgraph.ch import CompaniesHouseClient, CompaniesHouseError
from corpgraph.filings.documents import DocumentStore, FormatUnavailableError, NoDocumentError
from corpgraph.filings.ixbrl import IxbrlError, fetch_ixbrl_report
from corpgraph.models.ixbrl import (
    FigureResult,
    FigureValue,
    FilingFigures,
    IxbrlFact,
    IxbrlReport,
)
from corpgraph.models.qa import FilingSelection, Period, QuestionPlan


@dataclass(frozen=True)
class _Spec:
    # Concept local names, best first. The first one the filing tags is used; later ones are other
    # taxonomies' names for the same thing (FRC's UK taxonomy, then IFRS).
    concepts: tuple[str, ...]
    # A balance-sheet figure is a value at a date; the rest cover a period.
    instant: bool
    label: str
    # A head count, not an amount of money.
    count: bool = False


_SPECS: dict[str, _Spec] = {
    "turnover": _Spec(("TurnoverRevenue", "Revenue"), False, "turnover"),
    "gross_profit": _Spec(("GrossProfitLoss", "GrossProfit"), False, "gross profit"),
    "operating_profit": _Spec(
        ("OperatingProfitLoss", "ProfitLossFromOperatingActivities"), False, "operating profit"
    ),
    "profit_before_tax": _Spec(
        ("ProfitLossOnOrdinaryActivitiesBeforeTax", "ProfitLossBeforeTax"),
        False,
        "profit before tax",
    ),
    "profit_after_tax": _Spec(("ProfitLoss",), False, "profit for the year"),
    "net_assets": _Spec(("NetAssetsLiabilities",), True, "net assets"),
    # UK balance sheets state total assets LESS current liabilities, which is not this; only IFRS
    # accounts have a total-assets concept.
    "total_assets": _Spec(("Assets",), True, "total assets"),
    "cash": _Spec(("CashBankOnHand", "CashAndCashEquivalents"), True, "cash"),
    "employees": _Spec(
        ("AverageNumberEmployeesDuringPeriod", "AverageNumberOfEmployees"),
        False,
        "average number of employees",
        count=True,
    ),
}
_PROFIT_AND_LOSS = {
    "turnover",
    "gross_profit",
    "operating_profit",
    "profit_before_tax",
    "profit_after_tax",
}


def metric_label(metric: str | None) -> str:
    """The words for a planner metric, e.g. 'profit_before_tax' -> 'profit before tax'."""
    spec = _SPECS.get(metric or "")
    return spec.label if spec else "the figure"


def _known_taxonomy(uri: str) -> bool:
    """FRC's UK taxonomy ('.../fr/<date>/core') or IFRS ('.../ifrs-full'). A concept with the same
    local name in a company's own extension namespace could mean anything, so it is not used."""
    return uri.startswith("http://xbrl.frc.org.uk/fr/") or uri.rstrip("/").endswith("/ifrs-full")


def figures_from_report(report: IxbrlReport, metric: str | None) -> FigureResult:
    """`metric` (a planner Metric) as the report's tags state it."""
    spec = _SPECS.get(metric or "")
    if spec is None:
        return FigureResult(
            metric=metric or "other",
            status="not_tagged",
            reason=f"No iXBRL concept is mapped for the metric '{metric or 'other'}'.",
        )
    facts = _headline_facts(report, spec)
    if not facts:
        return _absent(report, metric, spec)
    concept = facts[0].concept

    def distrust(why: str) -> FigureResult:
        return FigureResult(
            metric=metric,
            status="not_tagged",
            reason=f"{why}, so the tags cannot be trusted; read the PDF.",
        )

    # The tags are the preparer's work and some are wrong; each check below catches an error seen
    # in real filings (see tests/test_ixbrl_fixtures.py) and sends the question to the PDF instead
    # of answering with a number that may be wrong.
    wrong_unit = next((f.unit for f in facts if not _unit_fits(spec, f.unit)), "")
    if wrong_unit != "":
        return distrust(f"{concept} has the unit '{wrong_unit}', which does not fit {spec.label}")
    if any(f.printed_negative and f.value > 0 for f in facts):
        return distrust(
            f"The page prints {concept} as a negative (in brackets) but the tag is positive"
        )
    groups: dict[tuple, list[IxbrlFact]] = {}
    for fact in facts:
        groups.setdefault((fact.period.start, fact.period.end), []).append(fact)
    for (_, end), same in groups.items():
        if len({(f.value, f.unit) for f in same}) > 1:
            return distrust(f"{concept} is tagged with different values for the period to {end}")
    ordered = sorted(groups, key=lambda key: (key[1], key[0] or key[1]), reverse=True)
    current_end = report.period_end or ordered[0][1]
    if not any(end == current_end for _, end in ordered):
        return distrust(
            f"{concept} has no value for the period the report covers (ending {current_end}); "
            f"it is tagged for {', '.join(str(end) for _, end in ordered)}"
        )
    previous_end = next((end for _, end in ordered if end < current_end), None)
    values = []
    for start, end in ordered:
        fact = groups[(start, end)][0]
        role = "current" if end == current_end else "previous" if end == previous_end else "other"
        values.append(
            FigureValue(
                concept=fact.concept,
                value=fact.value,
                unit=fact.unit,
                period_start=start,
                period_end=end,
                role=role,
            )
        )
    return FigureResult(
        metric=metric,
        status="found",
        values=values,
        reason=f"Tagged as {facts[0].concept} in the accounts' iXBRL.",
    )


def _unit_fits(spec: _Spec, unit: str | None) -> bool:
    """Money is in a currency (an ISO 4217 code such as GBP or EUR); a head count is not."""
    is_currency = bool(unit and re.fullmatch(r"[A-Z]{3}", unit))
    return (not is_currency) if spec.count else is_currency


def _headline_facts(report: IxbrlReport, spec: _Spec) -> list[IxbrlFact]:
    for concept in spec.concepts:
        found = [
            f
            for f in report.facts
            if f.concept == concept
            and f.is_headline
            and f.period.is_instant == spec.instant
            and _known_taxonomy(f.taxonomy)
        ]
        if found:
            return found
    return []


def _absent(report: IxbrlReport, metric: str, spec: _Spec) -> FigureResult:
    if metric in _PROFIT_AND_LOSS:
        if report.dormant:
            return FigureResult(
                metric=metric,
                status="not_in_filing",
                reason="The accounts say the company was dormant, so they have no profit and "
                f"loss account and no {spec.label}.",
            )
        if report.profit_and_loss_not_delivered:
            return FigureResult(
                metric=metric,
                status="not_in_filing",
                reason="The directors chose not to deliver a profit and loss account with these "
                f"accounts (s.444 Companies Act 2006), so the filing has no {spec.label}.",
            )
    return FigureResult(
        metric=metric,
        status="not_tagged",
        reason=f"The filing's iXBRL does not tag {spec.label}; read the PDF.",
    )


def values_for_period(values: list[FigureValue], period: Period) -> list[FigureValue]:
    """The values that answer a question about `period`. A year means the financial year, matched
    on the year the period ENDS in (the made-up date, as in filing selection), not the filing
    date; a date means the period or balance sheet date that includes it."""
    if period.kind in ("none", "current"):
        return [v for v in values if v.role == "current"]
    if period.kind == "year":
        return [v for v in values if v.period_end.year == period.year]
    if period.kind == "range":
        return [v for v in values if period.year <= v.period_end.year <= period.end_year]
    return [v for v in values if _covers(v, period.as_of)]


def _covers(value: FigureValue, day: date) -> bool:
    if value.period_start is None:
        return value.period_end == day
    return value.period_start <= day <= value.period_end


async def read_figures(
    client: CompaniesHouseClient,
    store: DocumentStore,
    company_number: str,
    plan: QuestionPlan,
    selection: FilingSelection,
) -> list[FilingFigures]:
    """For a financial question, read each selected filing that has iXBRL, in selection order.

    A filing whose iXBRL cannot be fetched or parsed is reported with its error (and so needs the
    PDF path); it never stops the others. Not a financial question: nothing to read.
    """
    if plan.intent != "financial_figure":
        return []
    chosen = [s for s in selection.selected if s.has_ixbrl is not False]

    async def one(selected) -> FilingFigures:
        base = {"transaction_id": selected.filing.transaction_id, "as_at": selected.as_at}
        try:
            report = await fetch_ixbrl_report(
                client, store, company_number, selected.filing.transaction_id
            )
        except (FormatUnavailableError, NoDocumentError, IxbrlError, CompaniesHouseError) as exc:
            return FilingFigures(**base, error=str(exc))
        result = figures_from_report(report, plan.metric)
        return FilingFigures(
            **base,
            report_period_end=report.period_end,
            result=result,
            matched=values_for_period(result.values, plan.period),
        )

    return list(await asyncio.gather(*(one(s) for s in chosen)))


def render_figures(figures: list[FilingFigures]) -> str:
    lines = []
    for f in figures:
        head = f"  {f.transaction_id} (accounts to {f.as_at})"
        if f.result is None:
            lines.append(f"{head}: iXBRL not usable ({f.error}); read the PDF")
            continue
        lines.append(f"{head}: {f.result.status} - {f.result.reason}")
        shown = f.matched or f.result.values
        for v in shown:
            start = f"{v.period_start} to " if v.period_start else "at "
            mark = "" if f.matched else "  (not in the asked period)"
            lines.append(
                f"      {v.value:,} {v.unit or ''}  {start}{v.period_end}  [{v.role}]{mark}"
            )
    return "\n".join(lines)
