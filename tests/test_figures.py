"""Reading a metric from a filing's tags (6.4): which concept, which period, and when not to trust.

Synthetic documents (built by test_ixbrl.build) so each rule is shown alone; the real filings that
motivated the trust checks are in test_ixbrl_fixtures.py.
"""

from datetime import date
from decimal import Decimal

import pytest
from test_ixbrl import BUS, CONTEXTS, build, num, txt

from corpgraph.ch import NotFoundError
from corpgraph.filings import FormatUnavailableError
from corpgraph.filings.ixbrl import IxbrlError, parse_ixbrl
from corpgraph.models import FilingItem
from corpgraph.models.ixbrl import FigureValue
from corpgraph.models.qa import FilingSelection, Period, QuestionPlan, SelectedFiling
from corpgraph.qa import figures
from corpgraph.qa.figures import figures_from_report, read_figures, values_for_period

IFRS = "http://xbrl.ifrs.org/taxonomy/2023-03-23/ifrs-full"


def result(body: str, metric: str, **kwargs):
    return figures_from_report(parse_ixbrl(build(body, **kwargs)), metric)


def values(res):
    return [(v.role, v.period_end.isoformat(), v.value) for v in res.values]


# --- found --------------------------------------------------------------------------------------


def test_current_and_comparative_values_are_returned_newest_first_with_their_roles():
    res = result(
        num("TurnoverRevenue", "cur", "300") + num("TurnoverRevenue", "prev", "200"), "turnover"
    )
    assert res.status == "found"
    assert values(res) == [
        ("current", "2025-12-31", Decimal(300)),
        ("previous", "2024-12-31", Decimal(200)),
    ]
    assert res.values[0].period_start == date(2025, 1, 1)
    assert res.values[0].unit == "GBP"
    assert not res.needs_pdf


def test_balance_sheet_metrics_are_values_at_a_date():
    res = result(
        num("NetAssetsLiabilities", "end", "50") + num("NetAssetsLiabilities", "pend", "40"),
        "net_assets",
    )
    assert values(res) == [
        ("current", "2025-12-31", Decimal(50)),
        ("previous", "2024-12-31", Decimal(40)),
    ]
    assert res.values[0].period_start is None


def test_every_mapped_metric_reads_its_own_concept():
    cases = {
        "turnover": ("TurnoverRevenue", "cur"),
        "gross_profit": ("GrossProfitLoss", "cur"),
        "operating_profit": ("OperatingProfitLoss", "cur"),
        "profit_before_tax": ("ProfitLossOnOrdinaryActivitiesBeforeTax", "cur"),
        "profit_after_tax": ("ProfitLoss", "cur"),
        "net_assets": ("NetAssetsLiabilities", "end"),
        "cash": ("CashBankOnHand", "end"),
    }
    everything = "".join(num(c, ctx, str(i + 1)) for i, (c, ctx) in enumerate(cases.values()))
    for i, metric in enumerate(cases):
        res = result(everything, metric)
        assert res.status == "found", metric
        assert res.values[0].value == i + 1, metric  # not another metric's number
        assert res.values[0].concept == cases[metric][0]


def test_employees_is_a_count_in_pure_units():
    res = result(num("AverageNumberEmployeesDuringPeriod", "cur", "12", unit="pure"), "employees")
    assert res.status == "found"
    assert res.values[0].unit == "pure"


def test_ifrs_concepts_are_read_when_the_uk_ones_are_absent():
    body = num("Revenue", "cur", "9", prefix="ifrs")
    res = result(body, "turnover", prefixes={"ifrs": IFRS})
    assert (res.status, res.values[0].value, res.values[0].concept) == ("found", 9, "Revenue")


def test_the_uk_concept_wins_over_an_ifrs_one():
    body = num("TurnoverRevenue", "cur", "1") + num("Revenue", "cur", "2", prefix="ifrs")
    assert result(body, "turnover", prefixes={"ifrs": IFRS}).values[0].value == 1


def test_a_loss_is_negative():
    res = result(
        num("ProfitLoss", "cur", "1,000", sign="-", format="ixt2:numdotdecimal"), "profit_after_tax"
    )
    assert res.values[0].value == -1000


def test_a_zero_is_a_value_not_an_absence():
    res = result(num("TurnoverRevenue", "cur", "-", format="ixt2:zerodash"), "turnover")
    assert (res.status, res.values[0].value) == ("found", 0)


def test_a_first_period_that_is_not_a_year_is_still_the_comparative():
    long_first = dict(
        CONTEXTS,
        prev="<xbrli:startDate>2023-08-08</xbrli:startDate><xbrli:endDate>2024-10-31</xbrli:endDate>",
    )
    body = num("TurnoverRevenue", "cur", "5") + num("TurnoverRevenue", "prev", "4")
    res = result(body, "turnover", contexts=long_first)
    assert res.values[1].role == "previous"
    assert res.values[1].period_start == date(2023, 8, 8)


# --- only the company's own figure, from a recognised taxonomy ---------------------------------


def test_a_value_about_a_part_of_the_company_is_not_the_companys_figure():
    ctx = (
        '<xbrli:context id="cls"><xbrli:entity><xbrli:identifier scheme="s">1</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="core:D">core:M</xbrldi:explicitMember>'
        "</xbrli:segment></xbrli:entity><xbrli:period><xbrli:startDate>2025-01-01</xbrli:startDate>"
        "<xbrli:endDate>2025-12-31</xbrli:endDate></xbrli:period></xbrli:context>"
    )
    res = result(num("ProfitLoss", "cls", "999"), "profit_after_tax", extra_contexts=ctx)
    assert res.status == "not_tagged"


def test_a_concept_in_a_companys_own_namespace_is_not_used():
    res = result(
        num("TurnoverRevenue", "cur", "5", prefix="x"),
        "turnover",
        prefixes={"x": "http://acme.example/ext"},
    )
    assert res.status == "not_tagged"


# --- not_in_filing and not_tagged ---------------------------------------------------------------


def test_a_dormant_company_has_no_profit_and_loss_and_the_pdf_will_not_have_one_either():
    res = result(txt("EntityDormantTruefalse", "true") + num("Equity", "end", "2"), "turnover")
    assert res.status == "not_in_filing"
    assert "dormant" in res.reason
    assert not res.needs_pdf


def test_directors_electing_not_to_deliver_the_profit_and_loss_is_not_in_filing():
    concept = "StatementThatDirectorsHaveElectedNotToDeliverProfitLossAccountUnderSection4445A"
    body = txt(concept, "Not delivered.", prefix="direp") + num("CashBankOnHand", "end", "7")
    res = result(body, "profit_before_tax", prefixes={"direp": BUS})
    assert res.status == "not_in_filing"
    assert "444" in res.reason


def test_that_statement_does_not_stop_a_balance_sheet_figure_or_a_figure_that_is_tagged():
    concept = "StatementThatDirectorsHaveElectedNotToDeliverProfitLossAccountUnderSection4445A"
    body = txt(concept, "Not delivered.", prefix="direp") + num("CashBankOnHand", "end", "7")
    body += num("ProfitLossOnOrdinaryActivitiesBeforeTax", "cur", "3", sign="-")
    assert result(body, "cash", prefixes={"direp": BUS}).status == "found"
    # A note can tag the figure even when the statement was not delivered: the tag is used.
    assert result(body, "profit_before_tax", prefixes={"direp": BUS}).values[0].value == -3


def test_a_metric_the_filing_does_not_tag_is_read_from_the_pdf_instead():
    res = result(num("Equity", "end", "5"), "turnover")
    assert res.status == "not_tagged"
    assert res.needs_pdf


def test_no_derived_figures_total_assets_is_not_summed_from_other_tags():
    body = (
        num("FixedAssets", "end", "5")
        + num("CurrentAssets", "end", "6")
        + num("TotalAssetsLessCurrentLiabilities", "end", "9")
    )
    assert result(body, "total_assets").status == "not_tagged"


def test_total_assets_is_read_when_the_taxonomy_has_the_concept():
    res = result(num("Assets", "end", "11", prefix="ifrs"), "total_assets", prefixes={"ifrs": IFRS})
    assert (res.status, res.values[0].value) == ("found", 11)


@pytest.mark.parametrize("metric", ["other", None, "no_such_metric"])
def test_a_metric_with_no_mapping_goes_to_the_pdf(metric):
    res = figures_from_report(parse_ixbrl(build(num("Equity", "end", "5"))), metric)
    assert res.status == "not_tagged"


# --- the trust checks ---------------------------------------------------------------------------


def test_a_value_printed_in_brackets_but_tagged_positive_is_not_trusted():
    body = f"<p>({num('ProfitLoss', 'cur', '1,000', format='ixt2:numdotdecimal')})</p>"
    res = result(body, "profit_after_tax")
    assert res.status == "not_tagged"
    assert "brackets" in res.reason


def test_a_value_printed_in_brackets_and_tagged_with_its_sign_is_trusted():
    tag = num("ProfitLoss", "cur", "1,000", format="ixt2:numdotdecimal", sign="-")
    res = result(f"<p>({tag})</p>", "profit_after_tax")
    assert (res.status, res.values[0].value) == ("found", -1000)


def test_brackets_around_an_expense_that_is_not_the_metric_do_not_matter():
    body = f"<p>({num('CostSales', 'cur', '5')})</p>" + num("TurnoverRevenue", "cur", "9")
    assert result(body, "turnover").status == "found"


def test_money_in_a_non_currency_unit_is_not_trusted():
    res = result(num("TurnoverRevenue", "cur", "5", unit="pure"), "turnover")
    assert res.status == "not_tagged"
    assert "unit" in res.reason


def test_a_head_count_in_a_currency_is_not_trusted():
    res = result(num("AverageNumberEmployeesDuringPeriod", "cur", "5", unit="GBP"), "employees")
    assert res.status == "not_tagged"


def test_two_different_values_for_the_same_period_are_not_trusted():
    res = result(
        num("TurnoverRevenue", "cur", "5") + num("TurnoverRevenue", "cur", "6"), "turnover"
    )
    assert res.status == "not_tagged"
    assert "different values" in res.reason


def test_balance_sheet_values_dated_away_from_the_reporting_period_are_not_trusted():
    # Seen in a real filing: instants at the START of each year while the report covers 2025.
    odd = dict(
        CONTEXTS,
        end="<xbrli:instant>2025-01-01</xbrli:instant>",
        pend="<xbrli:instant>2024-01-01</xbrli:instant>",
    )
    body = (
        num("NetAssetsLiabilities", "end", "5")
        + num("NetAssetsLiabilities", "pend", "4")
        + num("TurnoverRevenue", "cur", "1")
    )
    res = result(body, "net_assets", contexts=odd)
    assert res.status == "not_tagged"
    assert "no value for the period the report covers" in res.reason


def test_without_a_stated_period_the_newest_one_is_current():
    contexts = {k: v for k, v in CONTEXTS.items() if k in ("end", "pend")}
    res = result(
        num("CashBankOnHand", "end", "5") + num("CashBankOnHand", "pend", "4"),
        "cash",
        contexts=contexts,
    )
    assert [v.role for v in res.values] == ["current", "previous"]


# --- matching the question's period --------------------------------------------------------------


def fv(role, start, end):
    return FigureValue(
        concept="X", value=Decimal(1), unit="GBP", period_start=start, period_end=end, role=role
    )


CURRENT = fv("current", date(2025, 1, 1), date(2025, 12, 31))
PREVIOUS = fv("previous", date(2024, 1, 1), date(2024, 12, 31))
BALANCE = fv("current", None, date(2025, 12, 31))


@pytest.mark.parametrize(
    ("period", "expected"),
    [
        (Period(kind="none", year=None, end_year=None, as_of=None), [CURRENT]),
        (Period(kind="current", year=None, end_year=None, as_of=None), [CURRENT]),
        (Period(kind="year", year=2024, end_year=None, as_of=None), [PREVIOUS]),
        (Period(kind="year", year=2023, end_year=None, as_of=None), []),
        (Period(kind="range", year=2024, end_year=2025, as_of=None), [CURRENT, PREVIOUS]),
        (Period(kind="date", year=None, end_year=None, as_of=date(2024, 6, 30)), [PREVIOUS]),
        (Period(kind="date", year=None, end_year=None, as_of=date(2024, 12, 31)), [PREVIOUS]),
        (Period(kind="date", year=None, end_year=None, as_of=date(2026, 1, 1)), []),
    ],
)
def test_the_questions_period_picks_the_matching_values(period, expected):
    assert values_for_period([CURRENT, PREVIOUS], period) == expected


def test_a_balance_sheet_value_matches_a_date_only_on_its_balance_sheet_date():
    on = Period(kind="date", year=None, end_year=None, as_of=date(2025, 12, 31))
    off = Period(kind="date", year=None, end_year=None, as_of=date(2025, 6, 30))
    assert values_for_period([BALANCE], on) == [BALANCE]
    assert values_for_period([BALANCE], off) == []


def test_a_year_means_the_year_the_financial_year_ends_in():
    march = fv("current", date(2024, 4, 1), date(2025, 3, 31))
    period = Period(kind="year", year=2025, end_year=None, as_of=None)
    assert values_for_period([march], period) == [march]


# --- reading the selected filings -----------------------------------------------------------------


def plan(intent="financial_figure", metric="turnover", **period):
    return QuestionPlan(
        intent=intent,
        period=Period(**{"kind": "year", "year": 2025, "end_year": None, "as_of": None, **period}),
        metric=metric,
        ownership_focus=None,
        answerable_in_principle=True,
        unanswerable_reason=None,
    )


def selected(tid, has_ixbrl, as_at=date(2025, 12, 31)):
    item = FilingItem(transaction_id=tid, type="AA", date="2026-03-01", document_id=f"doc-{tid}")
    return SelectedFiling(rank=1, filing=item, as_at=as_at, reason="r", has_ixbrl=has_ixbrl)


async def test_each_selected_filing_with_ixbrl_is_read_and_matched_to_the_period(monkeypatch):
    report = parse_ixbrl(
        build(num("TurnoverRevenue", "cur", "300") + num("TurnoverRevenue", "prev", "200"))
    )
    calls = []

    async def fake_fetch(client, store, number, tid):
        calls.append((number, tid))
        return report

    monkeypatch.setattr(figures, "fetch_ixbrl_report", fake_fetch)
    selection = FilingSelection(
        company_number="12345678", selected=[selected("a", True), selected("b", False)]
    )
    out = await read_figures(None, None, "12345678", plan(year=2024), selection)

    assert calls == [("12345678", "a")]  # the PDF-only filing is left to the PDF path
    assert out[0].transaction_id == "a"
    assert out[0].report_period_end == date(2025, 12, 31)
    assert [(v.role, v.value) for v in out[0].matched] == [("previous", 200)]
    assert not out[0].needs_pdf


async def test_a_filing_whose_ixbrl_is_unknown_is_tried(monkeypatch):
    async def fake_fetch(client, store, number, tid):
        raise FormatUnavailableError("xhtml", ["pdf"])

    monkeypatch.setattr(figures, "fetch_ixbrl_report", fake_fetch)
    selection = FilingSelection(company_number="1", selected=[selected("a", None)])
    out = await read_figures(None, None, "1", plan(), selection)
    assert out[0].result is None
    assert out[0].needs_pdf
    assert "pdf" in out[0].error


@pytest.mark.parametrize(
    "error", [IxbrlError("not XML"), NotFoundError("gone"), FormatUnavailableError("xhtml", [])]
)
async def test_one_unreadable_filing_does_not_stop_the_others(monkeypatch, error):
    good = parse_ixbrl(build(num("TurnoverRevenue", "cur", "5")))

    async def fake_fetch(client, store, number, tid):
        if tid == "bad":
            raise error
        return good

    monkeypatch.setattr(figures, "fetch_ixbrl_report", fake_fetch)
    selection = FilingSelection(
        company_number="1", selected=[selected("bad", True), selected("ok", True)]
    )
    out = await read_figures(None, None, "1", plan(), selection)
    assert [(f.transaction_id, f.needs_pdf) for f in out] == [("bad", True), ("ok", False)]


async def test_questions_that_are_not_about_figures_read_nothing(monkeypatch):
    async def boom(*args):
        raise AssertionError("must not fetch")

    monkeypatch.setattr(figures, "fetch_ixbrl_report", boom)
    selection = FilingSelection(company_number="1", selected=[selected("a", True)])
    assert (
        await read_figures(None, None, "1", plan(intent="ownership", metric=None), selection) == []
    )


def test_render_says_what_was_found_and_what_was_not():
    ok = figures_from_report(parse_ixbrl(build(num("TurnoverRevenue", "cur", "5"))), "turnover")
    from corpgraph.models.ixbrl import FilingFigures

    text = figures.render_figures(
        [
            FilingFigures(
                transaction_id="a", as_at=date(2025, 12, 31), result=ok, matched=ok.values
            ),
            FilingFigures(transaction_id="b", as_at=date(2024, 12, 31), error="not XML"),
        ]
    )
    assert "found" in text and "5 GBP" in text
    assert "read the PDF" in text
