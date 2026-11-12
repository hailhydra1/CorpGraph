"""Triage tuning (after 6.3): what was learnt from two real scanned filings.

On a 236-page scanned annual report the first version of triage chose the strategic-report pages
for a turnover question and missed the income statement (page 123). The causes, each tested here:

- the contents page was on page 6, one page outside the 5-page window, and in two columns that the
  strict parser cannot read;
- a page that merely mentions "revenue" counted as found, and the pages were read from the front
  with a 40-page budget, so the statements (page 123 of 236) were never reached;
- keyword counts alone could not tell a statement from a note about it, whereas the page *title*
  can (the true income statement was ranked 28th of 236 by keywords alone for "profit before tax",
  and 5th after adding the title rule).

The documents are synthetic (see tests/test_triage.py); the layouts are modelled on the real pages.
"""

import pytest
from test_triage import (
    NET_ASSETS,
    OWNERSHIP,
    OWNERSHIP_NOTE,
    PROFIT_AND_LOSS,
    TURNOVER,
    PageReader,
    context,
    filler,
    make,
    plan,
)

from corpgraph.filings.inventory import (
    RUNS_TO_END,
    inventory_pdf,
    parse_scanned_contents,
)
from corpgraph.qa.targets import (
    HEADING_WEIGHT,
    heading_hit,
    score_page,
    score_text,
    target_for,
)
from corpgraph.qa.triage import OcrStrategy, OutlineStrategy, render_outcome, triage_pdf

STATEMENT_PAGE = [
    "Strategic report Governance Financial statements Additional information 121",
    "Group income statement",
    "Notes 2026 2025",
    "Revenue 73,712 69,916",
    "Cost of sales (67,375) (64,205)",
]


# --- headings: the signal that tells a statement from a mention -------------------------------


def test_a_title_in_the_first_lines_is_a_heading_even_with_a_running_header_above_it():
    assert heading_hit("\n".join(STATEMENT_PAGE), TURNOVER.titles) == "income statement"


def test_a_page_number_line_does_not_use_up_one_of_the_heading_lines():
    page = "121\n42\nStrategic report\nGroup balance sheet\nNotes 2026"
    assert heading_hit(page, ("balance sheet",)) == "balance sheet"


def test_ocr_that_dropped_the_spaces_still_finds_the_heading():
    assert heading_hit("12\nGroupincomestatement\nRevenue", ("income statement",))


def test_a_run_on_suffix_is_part_of_a_heading():
    page = "Group statement of comprehensive income/(loss)\nitems"
    assert heading_hit(page, ("statement of comprehensive income",))


@pytest.mark.parametrize(
    "line",
    [
        "Recognised in the Group income statement 352",  # title too far into the line
        "Note 7 Taxation: reconciliation of the tax charge to the income statement",  # too long
        "Further details of the income statement are given in the strategic report",
    ],
)
def test_a_sentence_that_mentions_the_title_is_not_a_heading(line):
    assert heading_hit(f"Strategic report\n{line}\nmore", ("income statement",)) is None


def test_a_title_lower_than_the_first_lines_is_not_a_heading():
    page = "\n".join(["Strategic report", "Our performance", "Key figures", "Highlights"])
    assert heading_hit(page + "\nIncome statement", ("income statement",)) is None


def test_a_heading_adds_its_weight_and_says_so():
    plain, _ = score_text("\n".join(STATEMENT_PAGE), TURNOVER.keywords)
    score, matched = score_page("\n".join(STATEMENT_PAGE), TURNOVER)
    assert score == plain + HEADING_WEIGHT
    assert matched[0] == "heading 'income statement'"


def test_a_paragraph_that_mentions_revenue_is_not_a_statement():
    prose = "Our revenue grew and revenue per store rose. Operating profit was ahead of last year."
    assert score_page(prose, TURNOVER)[0] < TURNOVER.min_score
    assert score_page("\n".join(STATEMENT_PAGE), TURNOVER)[0] >= TURNOVER.min_score


def test_ifrs_style_profit_and_loss_wording_is_matched():
    pbt = target_for(plan("financial_figure", metric="profit_before_tax"))
    assert score_text("Profit/(loss) before tax 1,234", pbt.keywords)[0] >= 3
    pat = target_for(plan("financial_figure", metric="profit_after_tax"))
    assert score_text("Profit/(loss) for the year 99", pat.keywords)[0] >= 3


def test_a_sentence_with_an_ownership_phrase_is_not_given_the_heading_weight():
    # "parent company" opens ordinary sentences, so ownership does not use headings at all.
    assert not OWNERSHIP.use_headings and TURNOVER.use_headings
    score, matched = score_page("The parent company is Acme", OWNERSHIP)
    assert score < OWNERSHIP.min_score * 2 and not any("heading" in m for m in matched)


def test_the_group_wording_of_the_notes_heading_is_recognised():
    assert "notes to the group financial statements" in TURNOVER.generic_titles


# --- a scan's contents page: further in, and in columns ---------------------------------------

# One OCR row per line of the page, so the second column's entry follows the first column's.
TWO_COLUMN_CONTENTS = [
    "Strategic report Financial statements",
    "Highlights 02 Independent auditor's report 9",
    "Contents 04 Group income statement 11",
    "Our business 06 Group balance sheet 12",
    "Chair's statement 07 Group cash flow statement 13",
    "Performance 08 Notes to the Group financial statements 14",
    "Governance 10 Five-year record 40",
]
TITLES = (*TURNOVER.titles, *TURNOVER.generic_titles)


def test_a_two_column_contents_page_gives_each_wanted_title_and_its_end():
    page = parse_scanned_contents(6, "\n".join(TWO_COLUMN_CONTENTS), TITLES)
    found = {e.title.lower(): (e.printed_page, e.printed_end_page) for e in page.entries}
    assert found["income statement"] == (11, 11)  # the next entry starts on 12
    assert found["notes to the group financial statements"] == (14, 39)  # next is 40


def test_the_last_entry_runs_to_the_end_of_the_document():
    text = "\n".join(
        [*TWO_COLUMN_CONTENTS[:-1], "Governance 10 Notes to the financial statements 14"]
    )
    page = parse_scanned_contents(6, text, TITLES)
    notes = next(e for e in page.entries if "notes" in e.title.lower())
    assert notes.printed_end_page == RUNS_TO_END


def test_spaces_that_ocr_dropped_inside_a_title_do_not_matter():
    text = "\n".join(TWO_COLUMN_CONTENTS).replace("Group income statement", "Groupincomestatement")
    page = parse_scanned_contents(6, text, TITLES)
    assert any(e.printed_page == 11 for e in page.entries)


def test_a_number_far_from_the_title_is_not_its_page():
    text = "\n".join(TWO_COLUMN_CONTENTS).replace(
        "Group income statement 11", "Group income statement and a great deal of other text here 11"
    )
    page = parse_scanned_contents(6, text, TITLES)
    assert all(e.title.lower() != "income statement" for e in page.entries)


@pytest.mark.parametrize(
    "text",
    [
        # The word is missing: a balance sheet also has words followed by numbers.
        "Balance sheet\nFixed assets 12\nCurrent assets 13\nCreditors 14\nNet assets 15\n"
        "Capital 16\nReserves 17\nShares 18",
        # The word is there but too few entries follow it.
        "Contents\nGroup income statement 11\nNotes 14",
        "",
    ],
)
def test_a_page_that_is_not_a_contents_page_is_not_read_as_one(text):
    assert parse_scanned_contents(6, text, TITLES) is None


def test_a_scanned_contents_page_on_page_six_is_found_and_read_across_columns(tmp_path):
    pages = [filler(n) for n in range(1, 41)]
    pages[5] = TWO_COLUMN_CONTENTS  # PDF page 6
    pages[12] = ["Group income statement", "Revenue 1,000", "Cost of sales (600)"]  # printed 11
    path, engine = make(tmp_path, pages, scan=range(1, 41))
    run = OutlineStrategy().rank(context(path, TURNOVER, engine))
    assert run.confident
    assert run.section_pages == [13]  # printed 11, two pages further in, a one-page section
    assert 6 in run.pages_ocrd and engine.reads <= 9


def test_a_contents_page_beyond_the_eighth_page_is_not_looked_for(tmp_path):
    pages = [filler(n) for n in range(1, 41)]
    pages[9] = TWO_COLUMN_CONTENTS  # PDF page 10
    path, engine = make(tmp_path, pages, scan=range(1, 41))
    run = OutlineStrategy().rank(context(path, TURNOVER, engine))
    assert not run.confident
    assert engine.reads == 8


def test_a_short_scan_keeps_the_five_page_window(tmp_path):
    pages = [filler(n) for n in range(1, 21)]
    pages[5] = TWO_COLUMN_CONTENTS  # PDF page 6 of 20: not worth reading 6 pages to find
    path, engine = make(tmp_path, pages, scan=range(1, 21))
    run = OutlineStrategy().rank(context(path, TURNOVER, engine))
    assert not run.confident and engine.reads == 5


# --- header scan: when the pages do not fit in the budget -------------------------------------


def titled_document(tmp_path, count, answer_page, page=PROFIT_AND_LOSS):
    pages = [filler(n) for n in range(1, count + 1)]
    pages[answer_page - 1] = page
    return make(tmp_path, pages, scan=range(1, count + 1))


def test_header_scan_finds_a_statement_far_beyond_the_page_budget(tmp_path):
    path, engine = titled_document(tmp_path, 40, 30)
    run = OcrStrategy().rank(context(path, TURNOVER, engine, max_ocr_pages=8))
    assert run.confident and run.candidates[0].page == 30
    assert run.pages_ocrd == [30]  # only the titled page was read in full
    assert run.headers_read == 40 and engine.strip_reads == 40 and engine.reads == 1
    assert any("1 have a title" in note for note in run.notes)


def test_pages_that_fit_in_the_budget_are_read_in_order_with_no_strips(tmp_path):
    path, engine = titled_document(tmp_path, 12, 9)
    run = OcrStrategy().rank(context(path, TURNOVER, engine, max_ocr_pages=40))
    assert run.headers_read == 0 and engine.strip_reads == 0
    assert run.candidates[0].page == 9


def test_a_page_that_only_mentions_the_title_is_not_read_in_full(tmp_path):
    mention = [
        "Strategic report",
        "Further details of the profit and loss account are given in the strategic report",
        "more",
    ]
    pages = [filler(n) for n in range(1, 21)]
    pages[4] = mention
    pages[14] = PROFIT_AND_LOSS
    path, engine = make(tmp_path, pages, scan=range(1, 21))
    run = OcrStrategy().rank(context(path, TURNOVER, engine, max_ocr_pages=8))
    assert run.pages_ocrd == [15]


def test_no_title_anywhere_falls_back_to_reading_the_first_pages(tmp_path):
    path, engine = make(tmp_path, [filler(n) for n in range(1, 31)], scan=range(1, 31))
    run = OcrStrategy().rank(context(path, TURNOVER, engine, max_ocr_pages=8))
    assert run.headers_read == 30 and run.pages_ocrd == list(range(1, 9))
    assert any("first pages were read in full" in note for note in run.notes)
    assert not run.confident


def test_every_titled_page_that_fits_the_budget_is_read(tmp_path):
    pages = [filler(n) for n in range(1, 31)]
    for n in (5, 10, 15, 20):
        pages[n - 1] = ["Balance sheet", f"Fixed assets {n}", "Net assets 5"]
    path, engine = make(tmp_path, pages, scan=range(1, 31))
    run = OcrStrategy().rank(context(path, NET_ASSETS, engine, max_ocr_pages=8))
    assert run.pages_ocrd == [5, 10, 15, 20]


def test_more_titled_pages_than_budget_reads_the_first_ones_and_says_so(tmp_path):
    pages = [filler(n) for n in range(1, 31)]
    for n in range(2, 14):
        pages[n - 1] = ["Balance sheet", f"Fixed assets {n}", "Net assets 5"]
    path, engine = make(tmp_path, pages, scan=range(1, 31))
    run = OcrStrategy().rank(context(path, NET_ASSETS, engine, max_ocr_pages=8))
    assert run.pages_ocrd == list(range(2, 10))
    assert any("the first 8 were read in full" in note for note in run.notes)


def test_a_huge_document_gets_a_thinned_header_scan_not_an_unbounded_one(tmp_path):
    path, engine = make(tmp_path, [filler(n) for n in range(1, 81)], scan=range(1, 81))
    run = OcrStrategy().rank(context(path, TURNOVER, engine, max_ocr_pages=8))
    assert run.headers_read == 48 and engine.strip_reads == 48  # 6 strips per page of budget


def test_notes_questions_are_still_read_from_the_back_with_no_header_scan(tmp_path):
    pages = [filler(n) for n in range(1, 41)]
    pages[34] = OWNERSHIP_NOTE
    path, engine = make(tmp_path, pages, scan=range(1, 41))
    run = OcrStrategy().rank(context(path, OWNERSHIP, engine, max_ocr_pages=8))
    assert run.headers_read == 0 and run.candidates[0].page == 35


def test_title_strips_are_counted_in_the_outcome(tmp_path):
    path, engine = titled_document(tmp_path, 40, 30)
    outcome = triage_pdf(path, TURNOVER, engine=engine, max_ocr_pages=8)
    # Pages 1-8 were already read in full (looking for a contents page), so need no strip.
    assert outcome.header_pages == list(range(9, 41))
    assert outcome.ocr_pages == [*range(1, 9), 30] and 30 in outcome.pages
    assert "32 title strips" in render_outcome(outcome)


def test_a_page_read_in_full_answers_a_header_read_from_the_cache(tmp_path):
    path, engine = make(tmp_path, [filler(1), filler(2)], scan={1, 2})
    reader = PageReader(path, inventory_pdf(path), engine)
    reader.text(1)
    assert reader.header(1) == reader.text(1)
    assert engine.strip_reads == 0
    reader.header(2)
    reader.header(2)
    assert engine.strip_reads == 1 and list(reader.header_seconds) == [2]


# --- the labelled cases the replay evaluation uses ---------------------------------------------


def test_the_labelled_cases_are_well_formed():
    from corpgraph.evals.triage_replay import ReplayOcr, load_cases, plan_for

    cases = load_cases()
    assert len(cases) >= 12
    for case in cases:
        assert case["document"].startswith("sha256:") and case["answer_page"] >= 1
        assert target_for(plan_for(case)) is not None, case

    engine = ReplayOcr({"3": "Header line\nGroup income statement\nRevenue\nA\nB\nC\nD"})
    assert engine.read(("strip", 3)).splitlines() == [
        "Header line",
        "Group income statement",
        "Revenue",
        "A",
        "B",
    ]
    assert engine.read(3).endswith("D") and engine.pages_read == [3] and engine.strips_read == 1
