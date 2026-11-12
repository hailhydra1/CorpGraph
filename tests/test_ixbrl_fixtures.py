"""The iXBRL fast path on seven real filings (6.4 Done-when: correct tagged values).

tests/fixtures/ixbrl holds the XHTML accounts of seven small companies as Companies House serves
them, with the names of directors, secretaries and auditors replaced by REDACTED (PLAN rule 7);
every number is untouched (checked when they were made: the parsed facts were identical).

EXPECTED was NOT copied from the parser. Each figure was read off the printed accounts: the same
filing's PDF, rendered to an image (these PDFs have no text layer) and read by eye. Where the right
answer is "the tags cannot be used" or "the filing has no such figure", that is what is expected.
The seventh file (the dormant company) has no PDF page read: its figures are its displayed text.

Real filings these tests came from:
  15056975  Engineering Acquisitions Ltd   medium; zero turnover; first period is 8.8.23-31.10.24
  02201553  ABS Consulting Ltd             small with a full P&L, audited
  14431027  Cyberteq Oversight Ltd         micro; tags WITHOUT signs for losses, a count tagged in
                                           GBP, balance sheet instants dated at the start of years
  14098620  Dadex Holdings Ltd             reports in EUR; P&L not delivered but a note tags the
                                           pre-tax loss; scale and sign attributes
  04095977  Bakery and Catering Supplies   no income statement delivered (s.444)
  14675204  Foodsave CIC                   losses; no turnover line at all
  13391258  Bakery and Bistro Ltd          dormant
"""

import re
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from corpgraph.filings.ixbrl import parse_ixbrl
from corpgraph.models.qa import Period
from corpgraph.qa.figures import figures_from_report, values_for_period

FIXTURES = Path(__file__).parent / "fixtures" / "ixbrl"
D = Decimal

# file -> (name, period start, period end, unit of money)
FILES = {
    "15056975_2025-10-31": (
        "Engineering Acquisitions Limited",
        date(2024, 11, 1),
        date(2025, 10, 31),
        "GBP",
    ),
    "02201553_2025-12-31": ("ABS Consulting Ltd", date(2025, 1, 1), date(2025, 12, 31), "GBP"),
    "14431027_2025-12-31": ("CYBERTEQ OVERSIGHT LTD", date(2025, 1, 1), date(2025, 12, 31), "GBP"),
    "14098620_2025-08-29": ("DADEX HOLDINGS LIMITED", date(2024, 9, 1), date(2025, 8, 29), "EUR"),
    "04095977_2025-10-31": (
        "BAKERY AND CATERING SUPPLIES LIMITED",
        date(2024, 11, 1),
        date(2025, 10, 31),
        "GBP",
    ),
    "14675204_2026-02-28": ("FOODSAVE CIC", date(2025, 3, 1), date(2026, 2, 28), "GBP"),
    "13391258_2022-05-31": ("BAKERY AND BISTRO LTD", date(2021, 5, 12), date(2022, 5, 31), "GBP"),
}

# file -> metric -> (current, previous). previous None = the filing has no comparative column.
FOUND = {
    "15056975_2025-10-31": {
        "turnover": (D(0), D(0)),
        "operating_profit": (D(0), D(0)),
        "profit_before_tax": (D(1_000_000), D(0)),
        "profit_after_tax": (D(1_000_000), D(0)),
    },
    "02201553_2025-12-31": {
        "turnover": (D(3_041_079), D(2_826_225)),
        "gross_profit": (D(995_294), D(848_071)),
        "operating_profit": (D(246_546), D(207_256)),
        "profit_before_tax": (D(247_598), D(208_506)),
        "profit_after_tax": (D(187_779), D(157_214)),
        "cash": (D(162_245), D(61_467)),
    },
    "14431027_2025-12-31": {
        "turnover": (D(28_600), D(6_900)),
        "gross_profit": (D(28_600), D(6_900)),
    },
    "14098620_2025-08-29": {
        "profit_before_tax": (D(-240_000), D(-279_349)),
        "net_assets": (D(1_329_933_421), D(1_023_174_289)),
        "cash": (D(1_208_523), D(1_000_000)),
        "employees": (D(15), D(13)),
    },
    "04095977_2025-10-31": {
        "cash": (D(290_899), D(210_352)),
        "employees": (D(2), D(3)),
    },
    "14675204_2026-02-28": {
        "gross_profit": (D(-6_280), D(-3_726)),
        "operating_profit": (D(17_468), D(-1_892)),
        "profit_before_tax": (D(17_468), D(-1_892)),
        "net_assets": (D(27_302), D(9_834)),
        "cash": (D(24_903), D(7_435)),
    },
    "13391258_2022-05-31": {
        "net_assets": (D(2), None),
        "cash": (D(2), None),
    },
}

PL = ("turnover", "gross_profit", "operating_profit", "profit_before_tax", "profit_after_tax")
# metric -> the files where the filing itself says the figure is not there.
NOT_IN_FILING = {
    "04095977_2025-10-31": PL,  # the directors chose not to deliver the income statement
    "13391258_2022-05-31": PL,  # dormant
}


def load(name: str):
    return parse_ixbrl((FIXTURES / f"{name}.xhtml").read_bytes())


@pytest.fixture(scope="module")
def reports():
    return {name: load(name) for name in FILES}


def test_there_are_at_least_five_real_filings():
    assert len(FILES) >= 5
    assert {p.stem for p in FIXTURES.glob("*.xhtml")} == set(FILES)


@pytest.mark.parametrize("name", FILES)
def test_the_company_and_its_reporting_period_are_read(name, reports):
    company, start, end, _ = FILES[name]
    report = reports[name]
    assert report.company_name == company
    assert report.company_number == name.split("_")[0]
    assert (report.period_start, report.period_end) == (start, end)


@pytest.mark.parametrize(
    ("name", "metric"),
    [(n, m) for n, metrics in FOUND.items() for m in metrics],
)
def test_the_tagged_values_are_the_printed_ones(name, metric, reports):
    current, previous = FOUND[name][metric]
    res = figures_from_report(reports[name], metric)

    assert res.status == "found", res.reason
    by_role = {v.role: v for v in res.values}
    assert by_role["current"].value == current
    assert by_role["current"].period_end == FILES[name][2]
    assert by_role["current"].unit == FILES[name][3] or metric == "employees"
    if previous is None:
        assert "previous" not in by_role
    else:
        assert by_role["previous"].value == previous
        assert by_role["previous"].period_end < by_role["current"].period_end


@pytest.mark.parametrize(("name", "metrics"), NOT_IN_FILING.items())
def test_a_figure_the_filing_says_is_absent_is_not_read_from_the_pdf(name, metrics, reports):
    for metric in metrics:
        res = figures_from_report(reports[name], metric)
        assert res.status == "not_in_filing", metric
        assert not res.needs_pdf


# Where the tags exist but cannot be trusted, or are missing: the PDF path takes over.
NOT_TAGGED = [
    # Cyberteq: the tags have no minus sign where the printed accounts show brackets.
    ("14431027_2025-12-31", "profit_before_tax", "brackets"),
    ("14431027_2025-12-31", "profit_after_tax", "brackets"),
    ("14431027_2025-12-31", "net_assets", "brackets"),
    # ... a head count tagged in pounds.
    ("14431027_2025-12-31", "employees", "unit"),
    # Dadex: no income statement, only a tagged note; Foodsave: no turnover line exists.
    ("14098620_2025-08-29", "turnover", "does not tag"),
    ("14675204_2026-02-28", "turnover", "does not tag"),
    # Neither ABS nor Engineering Acquisitions tags net assets (nor does any UK balance sheet tag
    # total assets).
    ("02201553_2025-12-31", "net_assets", "does not tag"),
    ("15056975_2025-10-31", "net_assets", "does not tag"),
    ("02201553_2025-12-31", "total_assets", "does not tag"),
]


@pytest.mark.parametrize(("name", "metric", "why"), NOT_TAGGED)
def test_untrustworthy_or_missing_tags_send_the_question_to_the_pdf(name, metric, why, reports):
    res = figures_from_report(reports[name], metric)
    assert res.status == "not_tagged"
    assert res.needs_pdf
    assert why in res.reason


def test_the_wrong_signed_values_in_the_cyberteq_filing_really_are_in_the_tags(reports):
    """The reason for the brackets check: the tag says +16,848 where the accounts print (16,848)."""
    facts = [
        f
        for f in reports["14431027_2025-12-31"].facts
        if f.concept == "ProfitLossOnOrdinaryActivitiesBeforeTax" and f.is_headline
    ]
    assert sorted(f.value for f in facts) == [16_848, 107_489]
    assert all(f.printed_negative for f in facts)


def test_a_comparative_column_answers_a_question_about_the_year_before(reports):
    """'Turnover in 2024' asked of the 2025 accounts: the prior-year column, matched on the year
    the period ends in."""
    res = figures_from_report(reports["02201553_2025-12-31"], "turnover")
    asked = Period(kind="year", year=2024, end_year=None, as_of=None)
    matched = values_for_period(res.values, asked)
    assert [(v.role, v.value, v.period_end) for v in matched] == [
        ("previous", D(2_826_225), date(2024, 12, 31))
    ]


def test_the_first_period_of_a_new_company_can_be_longer_than_a_year(reports):
    res = figures_from_report(reports["15056975_2025-10-31"], "turnover")
    previous = next(v for v in res.values if v.role == "previous")
    assert (previous.period_start, previous.period_end) == (date(2023, 8, 8), date(2024, 10, 31))


def test_euros_stay_euros_and_a_percentage_is_scaled(reports):
    dadex = reports["14098620_2025-08-29"]
    assert figures_from_report(dadex, "cash").values[0].unit == "EUR"
    rate = next(f for f in dadex.facts if f.concept == "ApplicableTaxRate" and f.is_headline)
    assert (rate.value, rate.unit) == (D("0.19"), "pure")  # printed 19, scale -2


def test_company_level_figures_are_kept_apart_from_share_classes_and_equity_components(reports):
    report = reports["04095977_2025-10-31"]
    assert any(not f.is_headline for f in report.facts)
    headline_equity = [f for f in report.facts if f.concept == "Equity" and f.is_headline]
    assert len({(f.period.end, f.value) for f in headline_equity}) == len(headline_equity)


def test_nothing_in_the_reports_names_a_person(reports):
    for name, report in reports.items():
        dumped = report.model_dump_json()
        assert "REDACTED" not in dumped, name  # the redaction marks are never read either


@pytest.mark.parametrize("name", FILES)
def test_the_fixture_files_carry_no_officer_names(name):
    text = (FIXTURES / f"{name}.xhtml").read_text(encoding="utf-8")
    officers = re.findall(
        r'name="[^"]*NameEntityOfficer"[^>]*>(.*?)</ix:nonNumeric>', text, flags=re.S
    )
    assert all(re.sub(r"<[^>]+>|\s", "", o) == "REDACTED" for o in officers), name


def test_unreadable_dates_are_reported_but_do_not_hide_the_period(reports):
    """Three of these files print their period as '31.10.25'; the format's two-digit year is not
    guessed at, and the period still comes from the numbers' contexts."""
    report = reports["15056975_2025-10-31"]
    assert any("EndDateForPeriodCoveredByReport" in p for p in report.problems)
    assert report.period_end == date(2025, 10, 31)
