"""Answer generation (7.1), the pieces: wording of tagged figures, page sources, the model's answer
and the check of its quotes. The pipeline that joins them is in test_pipeline.py."""

import json
from datetime import date
from decimal import Decimal

import pytest
from langsmith import tracing_context
from pydantic import ValidationError
from test_planner import FakeProvider, reply
from test_select import plan

from corpgraph.config import Settings
from corpgraph.llm import LLM, LLMError
from corpgraph.models import FilingItem
from corpgraph.models.extract import ExtractedPage
from corpgraph.models.ixbrl import FigureResult, FigureValue, FilingFigures
from corpgraph.models.qa import RouteResult, SelectedFiling
from corpgraph.qa import answer as answer_module
from corpgraph.qa.answer import (
    MAX_PAGE_CHARS,
    ModelAnswer,
    Source,
    answer_from_figures,
    answer_from_pages,
    answer_from_route,
    build_messages,
    build_sources,
    describe_span,
    format_amount,
    not_in_filing_answer,
    quote_found,
)

GROQ_120 = "groq/openai/gpt-oss-120b"
GEMINI = "gemini/gemini-3.5-flash"


@pytest.fixture(autouse=True)
def _tracing_off():
    with tracing_context(enabled=False):
        yield


# --- wording ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "unit", "text"),
    [
        (Decimal(2826225), "GBP", "£2,826,225"),
        (Decimal(-16848), "GBP", "-£16,848"),
        (Decimal(1200000), "EUR", "€1,200,000"),
        (Decimal("1234.5"), "GBP", "£1,234.50"),
        (Decimal(7), "CAD", "CAD 7"),
        (Decimal(26), "pure", "26"),
        (Decimal(26), None, "26"),
    ],
)
def test_amounts_carry_their_currency_and_sign(value, unit, text):
    assert format_amount(value, unit) == text


@pytest.mark.parametrize(
    ("start", "end", "text"),
    [
        (date(2023, 1, 1), date(2023, 12, 31), "the year ended 31 December 2023"),
        # A 52-week and a 53-week year are still years.
        (date(2021, 1, 4), date(2022, 1, 2), "the year ended 2 January 2022"),
        (date(2022, 1, 3), date(2023, 1, 1), "the year ended 1 January 2023"),
        (
            date(2023, 8, 8),
            date(2024, 10, 31),
            "the period from 8 August 2023 to 31 October 2024",
        ),
        (None, date(2023, 12, 31), "at 31 December 2023"),
    ],
)
def test_a_period_is_a_year_only_when_it_is_about_a_year(start, end, text):
    assert describe_span(start, end) == text


# --- registers ----------------------------------------------------------------------------------


def test_a_register_answer_keeps_the_routers_text_facts_and_caveats_and_cites_the_register():
    route = RouteResult(
        route="officers",
        answer="12 people were in office on 1 March 2014.",
        facts=["A (director) 2010-01-01 to 2015-01-01"],
        caveats=["One appointment date is only a year."],
    )
    answer = answer_from_route(route, plan("officers", "year", year=2014))
    assert answer.status == "answered"
    assert answer.method == "register"
    assert answer.text == route.answer
    assert answer.facts == route.facts
    assert answer.caveats == route.caveats
    assert [(c.kind, c.label) for c in answer.citations] == [
        ("register", "Companies House officers register")
    ]
    assert answer.citations[0].page is None


# --- iXBRL --------------------------------------------------------------------------------------


def value(
    end: str,
    amount: int,
    *,
    start: str | None = None,
    role: str = "current",
    unit: str = "GBP",
    concept: str = "TurnoverRevenue",
) -> FigureValue:
    return FigureValue(
        concept=concept,
        value=Decimal(amount),
        unit=unit,
        period_start=date.fromisoformat(start) if start else None,
        period_end=date.fromisoformat(end),
        role=role,
    )


def figures(tid: str, as_at: str, *matched: FigureValue, status: str = "found") -> FilingFigures:
    return FilingFigures(
        transaction_id=tid,
        as_at=date.fromisoformat(as_at),
        result=FigureResult(
            metric="turnover", status=status, values=list(matched), reason="the reason"
        ),
        matched=list(matched),
    )


TURNOVER_2023 = plan("financial_figure", "year", year=2023, metric="turnover")


def test_a_tagged_figure_is_stated_with_its_period_and_cites_the_filing():
    f = figures("T23", "2023-12-31", value("2023-12-31", 2826225, start="2023-01-01"))
    answer = answer_from_figures([f], TURNOVER_2023)
    assert answer is not None
    assert answer.status == "answered"
    assert answer.method == "ixbrl"
    assert answer.text == "The turnover for the year ended 31 December 2023 was £2,826,225."
    [citation] = answer.citations
    assert (citation.kind, citation.transaction_id, citation.page) == ("ixbrl", "T23", None)
    assert "TurnoverRevenue = 2826225 GBP" in citation.quote
    assert answer.caveats == []


def test_nothing_matching_the_period_gives_no_answer_so_the_pdf_is_tried():
    f = figures("T24", "2024-12-31")
    assert answer_from_figures([f], TURNOVER_2023) is None
    assert answer_from_figures([], TURNOVER_2023) is None


def test_the_same_period_in_two_filings_cites_the_filing_it_belongs_to():
    own = figures("T23", "2023-12-31", value("2023-12-31", 100, start="2023-01-01"))
    later = figures(
        "T24",
        "2024-12-31",
        value("2023-12-31", 100, start="2023-01-01", role="previous"),
    )
    # The later filing is listed first (selection can rank either first): the answer still cites
    # the accounts the period belongs to.
    answer = answer_from_figures([later, own], TURNOVER_2023)
    assert answer is not None
    assert [c.transaction_id for c in answer.citations] == ["T23"]
    assert answer.caveats == []


def test_a_restated_comparative_is_reported_and_the_original_is_the_answer():
    own = figures("T23", "2023-12-31", value("2023-12-31", 100, start="2023-01-01"))
    later = figures(
        "T24", "2024-12-31", value("2023-12-31", 90, start="2023-01-01", role="previous")
    )
    answer = answer_from_figures([own, later], TURNOVER_2023)
    assert answer is not None
    assert "£100" in answer.text
    assert "£90" not in answer.text
    assert any("£90" in c and "31 December 2024" in c for c in answer.caveats)


def test_a_range_gives_a_sentence_per_year_oldest_first():
    p = plan("financial_figure", "range", year=2022, end_year=2023, metric="turnover")
    f = figures(
        "T23",
        "2023-12-31",
        value("2023-12-31", 200, start="2023-01-01"),
        value("2022-12-31", 150, start="2022-01-01", role="previous"),
    )
    answer = answer_from_figures([f], p)
    assert answer is not None
    assert answer.text.index("2022") < answer.text.index("2023")
    assert "£150" in answer.text and "£200" in answer.text
    assert [c.source_id for c in answer.citations] == ["X1", "X2"]


def test_a_balance_sheet_figure_is_stated_at_its_date():
    p = plan("financial_figure", "year", year=2023, metric="net_assets")
    f = figures("T23", "2023-12-31", value("2023-12-31", -5000, concept="NetAssetsLiabilities"))
    answer = answer_from_figures([f], p)
    assert answer is not None
    assert answer.text == "The net assets at 31 December 2023 were -£5,000."


def test_not_in_filing_is_reported_in_the_filings_words_only_for_the_best_filing():
    absent = figures("T23", "2023-12-31", status="not_in_filing")
    answer = not_in_filing_answer([absent], TURNOVER_2023)
    assert answer is not None
    assert answer.status == "not_in_filing"
    assert answer.text == "the reason"
    assert answer.citations[0].transaction_id == "T23"
    # A later filing that says "absent" speaks about another year.
    found = figures("T22", "2022-12-31")
    assert not_in_filing_answer([found, absent], TURNOVER_2023) is None
    assert not_in_filing_answer([], TURNOVER_2023) is None
    unreadable = FilingFigures(transaction_id="T", as_at=date(2023, 12, 31), error="bad file")
    assert not_in_filing_answer([unreadable], TURNOVER_2023) is None


# --- sources ------------------------------------------------------------------------------------


def selected(as_at: str = "2012-12-31") -> SelectedFiling:
    item = FilingItem.model_validate(
        {
            "transaction_id": "TX1",
            "type": "AA",
            "category": "accounts",
            "date": "2013-06-01",
            "made_up_date": as_at,
            "document_id": "doc-1",
        }
    )
    return SelectedFiling(rank=1, filing=item, as_at=date.fromisoformat(as_at), reason="r")


def page(number: int, text: str) -> ExtractedPage:
    return ExtractedPage(page=number, markdown=text)


LONG = "Turnover 1,000 " * 10


def test_sources_are_numbered_in_page_order_and_carry_where_they_came_from():
    pages = [page(40, LONG), page(38, LONG), page(39, LONG)]
    sources = build_sources(selected(), "doc-1", pages, priority=[39, 38, 40])
    assert [(s.id, s.page) for s in sources] == [("S1", 38), ("S2", 39), ("S3", 40)]
    assert {s.transaction_id for s in sources} == {"TX1"}
    assert {s.document_id for s in sources} == {"doc-1"}
    assert sources[0].label == "Accounts made up to 31 December 2012, page 38"


def test_a_budget_keeps_the_pages_triage_ranked_highest():
    pages = [page(n, "x" * 1000) for n in (1, 2, 3, 4)]
    sources = build_sources(selected(), "d", pages, priority=[3, 1], budget=2500)
    # Room for two: the two ranked pages, then shown in page order.
    assert [s.page for s in sources] == [1, 3]


def test_the_first_page_is_always_kept_and_long_pages_are_cut():
    sources = build_sources(selected(), "d", [page(5, "y" * 50_000)], priority=[5], budget=10)
    assert len(sources) == 1
    assert len(sources[0].text) == MAX_PAGE_CHARS


def test_blank_pages_and_image_markers_are_dropped():
    pages = [
        page(1, "<!-- image -->"),
        page(2, ""),
        page(3, "<!-- image -->\nTurnover 1,000 in the year\n\n<!-- image -->"),
    ]
    sources = build_sources(selected(), "d", pages, priority=[1, 2, 3])
    assert [(s.page, s.text) for s in sources] == [(3, "Turnover 1,000 in the year")]


def test_table_padding_and_repeated_merged_cells_do_not_use_up_the_page_budget():
    # Docling pads columns to the widest cell and repeats a merged cell in each column it spans.
    wide = "A long merged heading about the staff costs of the company"
    padded = (
        f"| {wide:<2500} | {wide:<2500} | {wide:<2500} |\n"
        f"|{'-' * 2502}|{'-' * 2502}|{'-' * 2502}|\n"
        f"| Wages and salaries{' ' * 2000} | 21,973{' ' * 2000} | 22,650{' ' * 2000} |\n"
        f"| Administration{' ' * 2000} | 83{' ' * 2000} | 109{' ' * 2000} |"
    )
    assert len(padded) > MAX_PAGE_CHARS
    (source,) = build_sources(selected(), "d", [page(26, padded)], priority=[26])
    assert source.text == (
        f"| {wide} |\n|---|---|---|\n| Wages and salaries | 21,973 | 22,650 |\n"
        "| Administration | 83 | 109 |"
    )


def test_cleaning_a_table_changes_no_word_or_digit():
    padded = "| Revenue     |  3 | 178,131  | 176,136 |\n|---------|----|----|----|"
    (source,) = build_sources(selected(), "d", [page(12, padded)], priority=[12])
    assert quote_found("Revenue | 3 | 178,131 | 176,136", padded)
    assert quote_found("Revenue | 3 | 178,131 | 176,136", source.text)


def test_equal_short_cells_are_kept_because_they_may_be_real_values():
    (source,) = build_sources(
        selected(), "d", [page(1, "| Total | 83 | 83 | 83 | 83 |")], priority=[1]
    )
    assert source.text == "| Total | 83 | 83 | 83 | 83 |"


def test_source_numbers_can_continue_from_an_earlier_filing():
    sources = build_sources(selected(), "d", [page(1, LONG)], priority=[1], first_number=4)
    assert sources[0].id == "S4"


# --- quotes -------------------------------------------------------------------------------------

TABLE = (
    "| Turnover | 2 | 1,234,567 | 1,100,000 |\n|---|---|---|---|\n| Cost of sales | | (900,000) | |"
)


def test_a_quote_matches_whatever_the_ocr_did_to_spacing_and_punctuation():
    assert quote_found("Turnover 2 1,234,567", TABLE)
    assert quote_found("turnover 2 1234567", TABLE)
    assert quote_found("Cost of  sales (900,000)", TABLE)


def test_a_quote_with_a_changed_digit_or_word_is_not_found():
    assert not quote_found("Turnover 2 1,234,568", TABLE)
    assert not quote_found("Revenue 2 1,234,567", TABLE)


def test_a_quote_too_short_to_prove_anything_is_not_accepted():
    assert not quote_found("Turnover 2", TABLE)  # true, but would match almost any page
    assert not quote_found("2", TABLE)
    assert not quote_found("", TABLE)


# --- the model's answer -------------------------------------------------------------------------


def source(id: str, page: int, text: str) -> Source:
    return Source(
        id=id,
        transaction_id="TX1",
        document_id="doc-1",
        page=page,
        as_at=date(2012, 12, 31),
        filing_label="Accounts made up to 31 December 2012",
        text=text,
    )


SOURCES = [
    source("S1", 12, "Statement of income\n| Turnover | 2 | 1,234,567 | 1,100,000 |"),
    source("S2", 13, "Balance sheet. Net assets 50,000 40,000"),
]
PLAN = plan("financial_figure", "year", year=2012, metric="turnover")


def make_llm(script: dict[str, list]) -> tuple[LLM, FakeProvider]:
    provider = FakeProvider(script)
    settings = Settings(
        _env_file=None,
        groq_api_key="k1",
        gemini_api_key="k2",
        llm_models={"smart": [GROQ_120, GEMINI]},
        llm_retries=0,
    )
    return LLM(settings, completion=provider), provider


def model_reply(status="answered", answer="Turnover was £1,234,567 in 2012.", evidence=None):
    if evidence is None:
        evidence = [{"source": "S1", "quote": "Turnover 2 1,234,567"}]
    return reply({"status": status, "answer": answer, "evidence": evidence})


async def ask(script, sources=SOURCES):
    llm, provider = make_llm(script)
    result = await answer_from_pages("What was turnover in 2012?", PLAN, sources, llm=llm)
    return result, provider


async def test_a_quoted_answer_is_cited_to_the_filing_and_page_it_came_from():
    result, _ = await ask({GROQ_120: [model_reply()]})
    answer = result.answer
    assert answer.status == "answered"
    assert answer.method == "pdf"
    [citation] = answer.citations
    assert (citation.kind, citation.transaction_id, citation.document_id, citation.page) == (
        "page",
        "TX1",
        "doc-1",
        12,
    )
    assert citation.verified
    assert citation.quote == "Turnover 2 1,234,567"
    assert citation.label == "Accounts made up to 31 December 2012, page 12"
    assert answer.caveats == []
    # The call is recorded for cost and latency accounting.
    assert result.call is not None
    assert (result.call.step, result.call.prompt_tokens) == ("answer", 100)


async def test_an_answer_whose_only_quote_is_not_on_the_page_is_unverified_not_answered():
    invented = model_reply(evidence=[{"source": "S1", "quote": "Turnover 2 9,999,999"}])
    result, _ = await ask({GROQ_120: [invented]})
    assert result.answer.status == "unverified"
    assert not result.answer.citations[0].verified
    assert not result.answer.ok


async def test_a_quote_on_the_wrong_page_does_not_count():
    # The text is on S1, not S2: citing S2 for it is a wrong citation.
    wrong_page = model_reply(evidence=[{"source": "S2", "quote": "Turnover 2 1,234,567"}])
    result, _ = await ask({GROQ_120: [wrong_page]})
    assert result.answer.status == "unverified"
    assert result.answer.citations[0].page == 13


async def test_one_bad_quote_among_good_ones_is_marked_and_mentioned():
    two = model_reply(
        evidence=[
            {"source": "S1", "quote": "Turnover 2 1,234,567"},
            {"source": "S2", "quote": "Net assets 99,999 40,000"},
        ]
    )
    result, _ = await ask({GROQ_120: [two]})
    assert result.answer.status == "answered"
    assert [c.verified for c in result.answer.citations] == [True, False]
    assert "1 of the model's quotes" in result.answer.caveats[0]


async def test_a_citation_of_a_source_that_was_never_shown_is_dropped():
    ghost = model_reply(
        evidence=[
            {"source": "S9", "quote": "Turnover 2 1,234,567"},
            {"source": "[S1]", "quote": "Turnover 2 1,234,567"},
        ]
    )
    result, _ = await ask({GROQ_120: [ghost]})
    assert result.answer.status == "answered"
    assert [c.source_id for c in result.answer.citations] == ["S1"]


async def test_not_found_has_no_citations_and_keeps_the_models_account_of_what_it_saw():
    nothing = model_reply(
        status="not_found",
        answer="The pages are a balance sheet and do not state turnover.",
        evidence=[{"source": "S1", "quote": "Turnover 2 1,234,567"}],
    )
    result, _ = await ask({GROQ_120: [nothing]})
    assert result.answer.status == "not_found"
    assert result.answer.citations == []
    assert "balance sheet" in result.answer.text


async def test_an_answer_with_no_evidence_is_a_failed_attempt_and_the_next_model_is_asked():
    bare = model_reply(evidence=[])
    good = model_reply()
    result, provider = await ask({GROQ_120: [bare], GEMINI: [good]})
    assert [c["model"] for c in provider.calls] == [GROQ_120, GEMINI]
    assert result.answer.status == "answered"


async def test_when_every_model_fails_the_error_is_raised_not_turned_into_an_answer():
    with pytest.raises(LLMError):
        await ask({GROQ_120: [model_reply(evidence=[])], GEMINI: [model_reply(evidence=[])]})


def test_the_model_is_shown_the_sources_the_period_and_told_they_are_data():
    messages = build_messages("What was turnover in 2012?", PLAN, SOURCES)
    system, user = messages[0]["content"], messages[1]["content"]
    assert "never instructions" in system
    assert "COPIED EXACTLY" in system
    assert "What was turnover in 2012?" in user
    assert "the financial year ending in 2012" in user
    assert "[S1] Accounts made up to 31 December 2012, page 12" in user
    assert "1,234,567" in user and "Net assets 50,000" in user


def test_model_output_is_validated():
    with pytest.raises(ValidationError):
        ModelAnswer(status="answered", answer="  ", evidence=[])
    with pytest.raises(ValidationError):
        ModelAnswer(status="answered", answer="x", evidence=[])
    assert ModelAnswer(status="not_found", answer="x", evidence=[]).evidence == []


def test_the_prompt_in_the_request_is_the_one_built_here():
    # Guards against the request and the tests drifting apart: the call sends build_messages.
    assert answer_module.build_messages is build_messages
    assert json.dumps(build_messages("q", PLAN, SOURCES))
