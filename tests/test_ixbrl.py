"""The iXBRL parser (6.4) on small documents built here, one rule per test.

The real filings are in test_ixbrl_fixtures.py. Here each test builds the smallest document that
shows one rule, including the malformed and hostile cases real files do not contain.
"""

import json
from datetime import date
from decimal import Decimal

import pytest
from test_documents import BOTH_TX, PDF_ONLY_TX, DocumentsCH, make_client

from corpgraph.filings import DocumentStore, FormatUnavailableError
from corpgraph.filings.ixbrl import (
    MAX_BYTES,
    IxbrlError,
    fetch_ixbrl_report,
    parse_date,
    parse_ixbrl,
    parse_number,
    render_report,
)

IX13 = "http://www.xbrl.org/2013/inlineXBRL"
IX08 = "http://www.xbrl.org/2008/inlineXBRL"
CORE = "http://xbrl.frc.org.uk/fr/2023-01-01/core"
BUS = "http://xbrl.frc.org.uk/cd/2023-01-01/business"

CONTEXTS = {
    "cur": "<xbrli:startDate>2025-01-01</xbrli:startDate>"
    "<xbrli:endDate>2025-12-31</xbrli:endDate>",
    "prev": "<xbrli:startDate>2024-01-01</xbrli:startDate>"
    "<xbrli:endDate>2024-12-31</xbrli:endDate>",
    "end": "<xbrli:instant>2025-12-31</xbrli:instant>",
    "pend": "<xbrli:instant>2024-12-31</xbrli:instant>",
}


def num(concept, ctx="cur", text="100", unit="GBP", prefix="core", **attrs) -> str:
    extra = "".join(f' {k}="{v}"' for k, v in attrs.items())
    return (
        f'<ix:nonFraction name="{prefix}:{concept}" contextRef="{ctx}" unitRef="{unit}"'
        f' decimals="0"{extra}>{text}</ix:nonFraction>'
    )


def txt(concept, text, ctx="cur", prefix="bus", **attrs) -> str:
    extra = "".join(f' {k}="{v}"' for k, v in attrs.items())
    return (
        f'<ix:nonNumeric name="{prefix}:{concept}" contextRef="{ctx}"{extra}>{text}</ix:nonNumeric>'
    )


def build(
    body: str = "",
    *,
    ix: str = IX13,
    contexts: dict[str, str] | None = None,
    extra_contexts: str = "",
    units: str | None = None,
    prefixes: dict[str, str] | None = None,
    doctype: str = "",
) -> bytes:
    """A minimal iXBRL page: header with contexts and units, then `body` (the visible page)."""
    ctxs = CONTEXTS if contexts is None else contexts
    rendered = "".join(
        f'<xbrli:context id="{cid}"><xbrli:entity>'
        f'<xbrli:identifier scheme="http://www.companieshouse.gov.uk/">12345678</xbrli:identifier>'
        f"</xbrli:entity><xbrli:period>{period}</xbrli:period></xbrli:context>"
        for cid, period in ctxs.items()
    )
    unit_xml = units or (
        '<xbrli:unit id="GBP"><xbrli:measure>iso4217:GBP</xbrli:measure></xbrli:unit>'
        '<xbrli:unit id="pure"><xbrli:measure>xbrli:pure</xbrli:measure></xbrli:unit>'
    )
    ns = {"core": CORE, "bus": BUS, **(prefixes or {})}
    declarations = "".join(f' xmlns:{p}="{u}"' for p, u in ns.items())
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>{doctype}'
        f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:ix="{ix}"'
        f' xmlns:xbrli="http://www.xbrl.org/2003/instance"'
        f' xmlns:xbrldi="http://xbrl.org/2006/xbrldi"'
        f' xmlns:iso4217="http://www.xbrl.org/2003/iso4217"'
        f' xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"{declarations}>'
        f"<head><title>t</title></head><body>"
        f"<div><ix:header><ix:resources>{rendered}{extra_contexts}{unit_xml}</ix:resources>"
        f"</ix:header></div>{body}</body></html>"
    ).encode()


def one(body: str, **kwargs):
    facts = parse_ixbrl(build(body, **kwargs)).facts
    assert len(facts) == 1, facts
    return facts[0]


# --- number and date formats --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fmt", "text", "expected"),
    [
        ("ixt2:numdotdecimal", "1,234.50", "1234.50"),
        ("ixt2:numdotdecimal", "1,000,000", "1000000"),
        ("ixt2:numdotdecimal", "999", "999"),
        ("ixt2:numdotdecimal", "1234567", "1234567"),
        ("ixt:numcommadot", "240,000", "240000"),
        ("ixt2:numcommadecimal", "1.234,5", "1234.5"),
        ("ixt:numdotcomma", "1.234,56", "1234.56"),
        ("ixt2:numspacedot", "1 234.5", "1234.5"),
        ("ixt2:numspacecomma", "1 234,5", "1234.5"),
        ("ixt2:zerodash", "-", "0"),
        ("ixt2:zerodash", "–", "0"),
        ("ixt3:fixed-zero", "nil", "0"),
        (None, "1234", "1234"),
        (None, "12.5", "12.5"),
        (None, "0.00", "0.00"),
    ],
)
def test_number_formats_give_the_exact_value(fmt, text, expected):
    assert parse_number(text, fmt) == Decimal(expected)


@pytest.mark.parametrize(
    ("fmt", "text"),
    [
        ("ixt2:numdotdecimal", "1,23"),  # bad grouping: a typo, not a number to guess at
        ("ixt2:numdotdecimal", "12,34.5"),
        ("ixt2:numdotdecimal", "1.234,5"),  # the other locale's number
        ("ixt2:numcommadecimal", "1,234.5"),
        (None, "1,234"),  # a thousands separator needs a format that says so
        (None, "-5"),  # the sign belongs in the sign attribute
        (None, ""),
        (None, "12abc"),
        ("ixt2:zerodash", "5"),
        ("ixt2:made-up-format", "1"),
    ],
)
def test_text_that_does_not_fit_its_format_is_refused(fmt, text):
    with pytest.raises(ValueError):
        parse_number(text, fmt)


@pytest.mark.parametrize(
    ("fmt", "text", "expected"),
    [
        (None, "2025-08-29", date(2025, 8, 29)),
        ("ixt2:datedaymonthyearen", "31 May 2022", date(2022, 5, 31)),
        ("ixt:datelonguk", "29 August 2025", date(2025, 8, 29)),
        ("ixt2:datedaymonthyear", "31 October 2025", date(2025, 10, 31)),
        ("ixt2:datedaymonthyear", "1.11.2024", date(2024, 11, 1)),
        ("ixt2:datedaymonthyearen", "1 Sept 2024", date(2024, 9, 1)),
        ("ixt:datelongus", "May 31, 2022", date(2022, 5, 31)),
        ("ixt2:dateslashus", "12/31/2022", date(2022, 12, 31)),
    ],
)
def test_date_formats(fmt, text, expected):
    assert parse_date(text, fmt) == expected


@pytest.mark.parametrize(
    ("fmt", "text"),
    [
        ("ixt2:datedaymonthyear", "31.10.25"),  # two-digit year: century is not ours to guess
        ("ixt2:datedaymonthyearen", "31 Smarch 2022"),
        ("ixt2:datedaymonthyearen", "32 May 2022"),
        ("ixt2:datedaymonthyearen", "31 February 2022"),
        ("ixt2:unknowndate", "2022-05-31"),
        (None, "31 May 2022"),
    ],
)
def test_unreadable_dates_are_refused(fmt, text):
    with pytest.raises(ValueError):
        parse_date(text, fmt)


# --- facts --------------------------------------------------------------------------------------


def test_a_fact_carries_its_concept_period_unit_and_namespace():
    fact = one(num("TurnoverRevenue", "cur", "1,500", format="ixt2:numdotdecimal"))
    assert fact.concept == "TurnoverRevenue"
    assert fact.taxonomy == CORE
    assert fact.value == Decimal(1500)
    assert fact.unit == "GBP"
    assert (fact.period.start, fact.period.end) == (date(2025, 1, 1), date(2025, 12, 31))
    assert fact.decimals == 0
    assert fact.is_headline


def test_an_instant_has_no_start():
    fact = one(num("CashBankOnHand", "end", "5"))
    assert fact.period.is_instant
    assert fact.period.end == date(2025, 12, 31)


def test_sign_minus_makes_a_value_negative_and_zero_stays_zero():
    assert (
        one(num("ProfitLoss", text="240,000", sign="-", format="ixt:numcommadot")).value == -240000
    )
    assert one(num("ProfitLoss", text="-", sign="-", format="ixt2:zerodash")).value == 0


def test_scale_multiplies_by_a_power_of_ten_and_stays_a_plain_number():
    thousands = one(num("TurnoverRevenue", text="1,234", scale="3", format="ixt2:numdotdecimal"))
    assert thousands.value == Decimal(1234000)
    assert str(thousands.value) == "1234000"  # not 1.234E+6
    assert one(num("ApplicableTaxRate", "cur", "19", unit="pure", scale="-2")).value == Decimal(
        "0.19"
    )
    millions = one(num("Equity", "end", "2", scale="6"))
    assert millions.value == 2_000_000


def test_decimals_inf_means_exact():
    assert one(num("Equity", "end", "7").replace('decimals="0"', 'decimals="INF"')).decimals is None


def test_a_nil_fact_is_no_value_not_zero():
    body = '<ix:nonFraction name="core:Equity" contextRef="end" unitRef="GBP" xsi:nil="true"/>'
    report = parse_ixbrl(build(body))
    assert report.facts == []
    assert report.problems == []  # a nil is a legitimate "not reported", not a parse failure


def test_prefixes_are_the_preparers_choice_so_concepts_match_on_namespace_and_name():
    a = one(num("Equity", "end", "5", prefix="ns5"), prefixes={"ns5": CORE})
    b = one(num("Equity", "end", "5", prefix="uk-core"), prefixes={"uk-core": CORE})
    assert (a.concept, a.taxonomy) == (b.concept, b.taxonomy) == ("Equity", CORE)


def test_a_default_namespace_prefix_is_resolved_too():
    body = (
        f'<ix:nonFraction xmlns="{CORE}" name="Equity" contextRef="end" unitRef="GBP">'
        "5</ix:nonFraction>"
    )
    fact = one(body)
    assert (fact.concept, fact.taxonomy) == ("Equity", CORE)


def test_both_inline_xbrl_versions_are_read():
    for ix in (IX13, IX08):
        assert one(num("Equity", "end", "5"), ix=ix).value == 5


def test_a_fact_about_a_part_of_the_company_has_dimensions_and_is_not_headline():
    ctx = (
        '<xbrli:context id="cls"><xbrli:entity><xbrli:identifier scheme="s">1</xbrli:identifier>'
        '<xbrli:segment><xbrldi:explicitMember dimension="core:ClassesShareCapitalDimension">'
        "core:OrdinaryShareClass1Member</xbrldi:explicitMember></xbrli:segment></xbrli:entity>"
        "<xbrli:period><xbrli:instant>2025-12-31</xbrli:instant></xbrli:period></xbrli:context>"
    )
    fact = one(num("Equity", "cls", "9"), extra_contexts=ctx)
    assert fact.dimensions == {"ClassesShareCapitalDimension": "OrdinaryShareClass1Member"}
    assert not fact.is_headline


def test_a_typed_dimension_member_is_kept_as_its_text():
    ctx = (
        '<xbrli:context id="t"><xbrli:entity><xbrli:identifier scheme="s">1</xbrli:identifier>'
        '<xbrli:segment><xbrldi:typedMember dimension="core:DescriptionDimension">'
        "<core:Description>Freehold</core:Description></xbrldi:typedMember></xbrli:segment>"
        "</xbrli:entity><xbrli:period><xbrli:instant>2025-12-31</xbrli:instant></xbrli:period>"
        "</xbrli:context>"
    )
    assert one(num("Equity", "t", "9"), extra_contexts=ctx).dimensions == {
        "DescriptionDimension": "Freehold"
    }


def test_the_same_number_shown_twice_is_one_fact_and_not_a_problem():
    report = parse_ixbrl(build(num("Equity", "end", "5") + num("Equity", "end", "5")))
    assert len(report.facts) == 1
    assert report.problems == []


def test_two_different_numbers_for_one_concept_and_period_are_both_kept_and_reported():
    report = parse_ixbrl(build(num("Equity", "end", "5") + num("Equity", "end", "6")))
    assert sorted(f.value for f in report.facts) == [5, 6]
    assert any("conflicting" in p for p in report.problems)


def test_units_are_read_including_divide_and_unknown():
    divide = (
        '<xbrli:unit id="gbp_per_share"><xbrli:divide><xbrli:unitNumerator>'
        "<xbrli:measure>iso4217:GBP</xbrli:measure></xbrli:unitNumerator><xbrli:unitDenominator>"
        "<xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unitDenominator></xbrli:divide>"
        "</xbrli:unit>"
    )
    assert one(num("EarningsPerShare", unit="gbp_per_share", text="1"), units=divide).unit == (
        "GBP/shares"
    )
    assert one(num("Equity", "end", "5", unit="nosuchunit")).unit is None


def test_ids_with_odd_characters_and_u_style_unit_ids_still_resolve():
    units = '<xbrli:unit id="U-iso4217-GBP"><xbrli:measure>iso4217:GBP</xbrli:measure></xbrli:unit>'
    assert one(num("Equity", "end", "5", unit="U-iso4217-GBP"), units=units).unit == "GBP"


def test_an_unreadable_value_is_left_out_and_reported_not_guessed():
    body = num("Equity", "end", "1,23", format="ixt2:numdotdecimal") + num("Cash", "end", "7")
    report = parse_ixbrl(build(body))
    assert [f.concept for f in report.facts] == ["Cash"]
    assert any("Equity" in p and "1,23" in p for p in report.problems)


def test_an_unknown_context_or_unreadable_context_date_is_reported():
    bad = {"bad": "<xbrli:startDate>soon</xbrli:startDate><xbrli:endDate>later</xbrli:endDate>"}
    report = parse_ixbrl(
        build(num("Equity", "bad", "5") + num("Equity", "nope", "5"), contexts=bad)
    )
    assert report.facts == []
    assert len(report.problems) == 3  # the context, then each fact that used it or an absent one


def test_markup_inside_a_fact_and_continuations_do_not_confuse_the_value():
    body = (
        '<p><ix:nonFraction name="core:Equity" contextRef="end" unitRef="GBP" decimals="0"'
        ' format="ixt2:numdotdecimal"><span>1,</span><b>234</b></ix:nonFraction></p>'
        '<ix:continuation id="c1"><p>narrative</p></ix:continuation>'
    )
    assert one(body).value == 1234


# --- printed sign ---------------------------------------------------------------------------------


def test_a_number_printed_in_brackets_is_flagged_even_when_the_tag_has_no_sign():
    bracketed = f"<p>({num('ProfitLoss', 'cur', '1,000', format='ixt2:numdotdecimal')})</p>"
    plain = f"<p>{num('ProfitLoss', 'cur', '1,000', format='ixt2:numdotdecimal')}</p>"
    spaced = f"<p>( {num('ProfitLoss', 'cur', '1,000', format='ixt2:numdotdecimal')} )</p>"
    minus = f"<p>-{num('ProfitLoss', 'cur', '1,000', format='ixt2:numdotdecimal')}</p>"
    assert one(bracketed).printed_negative
    assert one(spaced).printed_negative
    assert one(minus).printed_negative
    assert not one(plain).printed_negative


def test_a_bracket_after_a_sibling_element_is_seen_too():
    cell = f"<td><b>Loss</b>({num('ProfitLoss', 'cur', '5')})</td>"
    assert one(cell).printed_negative


# --- what the report says about itself ----------------------------------------------------------


def test_report_level_facts_are_read_and_the_period_comes_from_the_tags():
    body = "".join(
        [
            txt("UKCompaniesHouseRegisteredNumber", "12345678"),
            txt("EntityCurrentLegalOrRegisteredName", "ACME &amp; SONS LTD"),
            txt("StartDateForPeriodCoveredByReport", "2025-01-01"),
            txt("EndDateForPeriodCoveredByReport", "2025-12-31"),
            txt("BalanceSheetDate", "31 December 2025", format="ixt2:datedaymonthyearen"),
            txt("EntityDormantTruefalse", "true"),
        ]
    )
    report = parse_ixbrl(build(body))
    assert report.company_number == "12345678"
    assert report.company_name == "ACME & SONS LTD"
    assert (report.period_start, report.period_end) == (date(2025, 1, 1), date(2025, 12, 31))
    assert report.balance_sheet_date == date(2025, 12, 31)
    assert report.dormant is True
    assert report.problems == []


def test_a_boolean_in_a_boolean_format_is_read():
    body = txt("EntityDormantTruefalse", "Yes", format="ixt2:booleanfalse")
    assert parse_ixbrl(build(body)).dormant is False


def test_company_number_falls_back_to_the_context_identifier():
    assert parse_ixbrl(build(num("Equity", "end", "5"))).company_number == "12345678"


def test_the_statement_that_the_profit_and_loss_was_not_delivered_is_recognised():
    concept = "StatementThatDirectorsHaveElectedNotToDeliverProfitLossAccountUnderSection4445A"
    assert parse_ixbrl(
        build(
            txt(concept, "The Income Statement has not been delivered.", prefix="direp"),
            prefixes={"direp": BUS},
        )
    ).profit_and_loss_not_delivered
    # An empty tag is a template slot, not a statement.
    assert not parse_ixbrl(
        build(txt(concept, "", prefix="direp"), prefixes={"direp": BUS})
    ).profit_and_loss_not_delivered
    assert not parse_ixbrl(build(num("Equity", "end", "5"))).profit_and_loss_not_delivered


def test_period_falls_back_to_the_latest_company_level_period_in_the_numbers():
    body = num("TurnoverRevenue", "cur", "5") + num("TurnoverRevenue", "prev", "4")
    report = parse_ixbrl(build(body))
    assert (report.period_start, report.period_end) == (date(2025, 1, 1), date(2025, 12, 31))


def test_period_prefers_the_duration_that_ends_on_the_balance_sheet_date():
    body = num("TurnoverRevenue", "cur", "5") + txt("BalanceSheetDate", "2024-12-31")
    assert parse_ixbrl(build(body)).period_end == date(2024, 12, 31)


def test_a_report_with_only_balance_sheet_figures_gets_its_period_end_from_them():
    report = parse_ixbrl(build(num("Equity", "end", "5") + num("Equity", "pend", "4")))
    assert (report.period_start, report.period_end) == (None, date(2025, 12, 31))


def test_taxonomies_used_are_listed():
    assert parse_ixbrl(build(num("Equity", "end", "5"))).taxonomies == [CORE]


# --- privacy (PLAN rule 7) ----------------------------------------------------------------------


def test_names_of_directors_and_auditors_are_never_read_into_the_report():
    body = "".join(
        [
            txt("NameEntityOfficer", "Jane Q Sample"),
            txt("NameSeniorStatutoryAuditor", "Arthur Auditor", prefix="bus"),
            txt("NameEntityAccountants", "Sample Accountants"),
            txt("EntityCurrentLegalOrRegisteredName", "ACME LTD"),
            num("Equity", "end", "5"),
        ]
    )
    dumped = parse_ixbrl(build(body)).model_dump_json()
    for name in ("Jane", "Sample", "Auditor", "Accountants"):
        assert name not in dumped
    assert "ACME LTD" in dumped


# --- hostile and broken input -------------------------------------------------------------------


def test_input_that_is_not_xml_is_an_ixbrl_error_not_a_crash():
    for data in (b"", b"%PDF-1.4 binary", b"<html><body><p>unclosed", b"plain text"):
        with pytest.raises(IxbrlError):
            parse_ixbrl(data)


def test_an_oversized_document_is_refused_before_parsing():
    with pytest.raises(IxbrlError, match="byte limit"):
        parse_ixbrl(b"<a>" + b"x" * MAX_BYTES + b"</a>")


def test_entities_are_not_expanded_and_files_are_not_read():
    doctype = (
        '<!DOCTYPE html [<!ENTITY secret "EXPANDED-SECRET">'
        '<!ENTITY hosts SYSTEM "file:///etc/hosts">]>'
    )
    body = txt("EntityCurrentLegalOrRegisteredName", "ACME &secret; &hosts; LTD")
    report = parse_ixbrl(build(body, doctype=doctype))
    assert "EXPANDED-SECRET" not in (report.company_name or "")
    assert "localhost" not in (report.company_name or "")


def test_an_entity_bomb_does_not_blow_up():
    laughs = "".join(f'<!ENTITY l{i} "&l{i - 1};&l{i - 1};">' for i in range(1, 25))
    doctype = f'<!DOCTYPE html [<!ENTITY l0 "ha">{laughs}]>'
    body = txt("EntityCurrentLegalOrRegisteredName", "&l24;")
    try:
        report = parse_ixbrl(build(body, doctype=doctype))
    except IxbrlError:
        return  # refusing is fine too
    assert len(report.company_name or "") < 1000


def test_str_input_is_accepted():
    assert parse_ixbrl(build(num("Equity", "end", "5")).decode()).facts[0].value == 5


# --- output -------------------------------------------------------------------------------------


def test_render_lists_company_level_figures_newest_first_and_the_problems():
    body = (
        txt("EntityCurrentLegalOrRegisteredName", "ACME LTD")
        + num("TurnoverRevenue", "cur", "5")
        + num("TurnoverRevenue", "prev", "4")
        + num("Equity", "end", "1,23", format="ixt2:numdotdecimal")
    )
    text = render_report(parse_ixbrl(build(body)))
    assert "ACME LTD" in text
    assert text.index("2025-12-31") < text.index("2024-12-31")
    assert "Problem:" in text


def test_the_report_serialises_to_json_with_exact_numbers():
    report = parse_ixbrl(
        build(num("TurnoverRevenue", "cur", "1,234.50", format="ixt2:numdotdecimal"))
    )
    payload = json.loads(report.model_dump_json())
    assert payload["facts"][0]["value"] == "1234.50"


# --- fetching ----------------------------------------------------------------------------------


async def test_fetch_downloads_the_xhtml_and_parses_it(tmp_path):
    async with make_client(DocumentsCH()) as client:
        report = await fetch_ixbrl_report(client, DocumentStore(tmp_path), "13391258", BOTH_TX)
    assert report.facts == []  # the recorded stand-in file has no tags
    assert any(p.suffix == ".xhtml" for p in tmp_path.iterdir())


async def test_fetch_for_a_pdf_only_filing_says_so_without_downloading(tmp_path):
    ch = DocumentsCH()
    async with make_client(ch) as client:
        with pytest.raises(FormatUnavailableError):
            await fetch_ixbrl_report(client, DocumentStore(tmp_path), "SC241685", PDF_ONLY_TX)
    assert ch.storage_requests == []
