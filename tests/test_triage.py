"""Page triage (6.2): each strategy alone, then the chain on ten documents.

The documents are built at test time (tests/pdf_builders.py), so no binary and no real filing is
committed. A "scanned" page is a bitmap with no text layer; FakeOcr reads it by recognising the
rendered pixels and returning the lines the page was drawn from, so what is tested is triage
(which pages get read, in what order, what is concluded), not RapidOCR's accuracy. One test at the
end runs the real RapidOCR on a scanned page.
"""

import threading
from dataclasses import dataclass, field

import pypdfium2 as pdfium
import pytest
from pdf_builders import build_pdf

from corpgraph.filings.inventory import inventory_pdf
from corpgraph.models.qa import Period, QuestionPlan
from corpgraph.qa.cancel import Cancelled
from corpgraph.qa.ocr import crop_header, lines_from_boxes, render_page
from corpgraph.qa.targets import collapse, score_text, target_for
from corpgraph.qa.triage import (
    OcrStrategy,
    OutlineStrategy,
    PageReader,
    TextLayerStrategy,
    TriageContext,
    render_outcome,
    triage_pdf,
    with_neighbours,
)


def plan(intent, *, metric=None, focus=None, answerable=True) -> QuestionPlan:
    return QuestionPlan(
        intent=intent,
        period=Period(kind="none", year=None, end_year=None, as_of=None),
        metric=metric,
        ownership_focus=focus,
        answerable_in_principle=answerable,
        unanswerable_reason=None if answerable else "not in the filings",
    )


OWNERSHIP = target_for(plan("ownership", focus="ultimate_parent"))
TURNOVER = target_for(plan("financial_figure", metric="turnover"))
NET_ASSETS = target_for(plan("financial_figure", metric="net_assets"))
OFFICERS = target_for(plan("officers"))
EMPLOYEES = target_for(plan("financial_figure", metric="employees"))


def filler(n: int) -> list[str]:
    # Distinct on every page, so no two scanned pages render to the same bitmap.
    return [f"Page {n} of the accounts", f"Nothing relevant here, reference {n * 7919}"]


OWNERSHIP_NOTE = [
    "Notes to the financial statements",
    "Ultimate parent undertaking",
    "The ultimate controlling party is Acme Holdings plc",
]
PROFIT_AND_LOSS = [
    "Profit and loss account",
    "Turnover 1,000,000",
    "Cost of sales (600,000)",
    "Gross profit 400,000",
    "Administrative expenses (250,000)",
    "Operating profit 150,000",
]
BALANCE_SHEET = ["Balance sheet", "Fixed assets 12,345", "Net assets 13,579"]
DIRECTORS_REPORT = ["Directors' report", "The directors who held office during the year were:"]
EMPLOYEE_NOTE = [
    "Employees",
    "The average monthly number of employees was 42",
    "Staff costs 90,000",
]


class FakeOcr:
    """Reads a scanned page by recognising its bitmap. Fails loudly on a page it was not given.

    A title strip (the cropped top of the page) is recognised the same way and reads the first
    three lines of the page, which is what the real strip returns: the running header and the
    page's title. Strips are counted in `strip_reads`, whole pages in `reads`."""

    def __init__(self, path, texts: dict[int, list[str]]) -> None:
        document = pdfium.PdfDocument(str(path))
        try:
            self._by_image = {}
            self._strips = {}
            for n, lines in texts.items():
                image = render_page(document, n)
                self._by_image[image.tobytes()] = "\n".join(lines)
                self._strips[crop_header(image).tobytes()] = "\n".join(lines[:3])
        finally:
            document.close()
        self.reads = 0
        self.strip_reads = 0

    def read(self, image) -> str:
        key = image.tobytes()
        if key in self._strips:
            self.strip_reads += 1
            return self._strips[key]
        self.reads += 1
        return self._by_image[key]


def make(tmp_path, pages, *, scan=(), outline=None, name="doc.pdf"):
    path = build_pdf(tmp_path / name, pages, scan=set(scan), outline=outline)
    engine = FakeOcr(path, {n: pages[n - 1] for n in scan}) if scan else None
    return path, engine


def context(path, target, engine=None, *, scope=None, max_ocr_pages=40):
    inventory = inventory_pdf(path)
    reader = PageReader(path, inventory, engine)
    return TriageContext(inventory, reader, target, scope=scope, max_ocr_pages=max_ocr_pages)


# --- keywords and targets ---------------------------------------------------------------------


def test_collapse_ignores_case_spacing_and_punctuation():
    assert collapse("Directors' Report") == collapse("directorsreport") == "directorsreport"


def test_score_text_finds_a_phrase_whose_spaces_ocr_dropped():
    score, matched = score_text("Theultimate parentundertaking is X", (("ultimate parent", 3),))
    assert (score, matched) == (3, ["ultimate parent"])


def test_score_text_counts_a_phrase_at_most_twice_and_adds_weights():
    keywords = (("turnover", 3), ("gross profit", 1))
    text = "turnover " * 10 + "gross profit"
    assert score_text(text, keywords) == (3 * 2 + 1, ["turnover", "gross profit"])
    assert score_text("nothing", keywords) == (0, [])


def test_every_answerable_intent_has_a_target_and_the_rest_do_not():
    for intent in ("ownership", "officers", "address", "status_event"):
        assert target_for(plan(intent)) is not None
    assert target_for(plan("other")) is None
    assert target_for(plan("ownership", answerable=False)) is None
    for metric in (
        "turnover",
        "gross_profit",
        "operating_profit",
        "profit_before_tax",
        "profit_after_tax",
        "net_assets",
        "total_assets",
        "cash",
        "employees",
        "other",
    ):
        assert target_for(plan("financial_figure", metric=metric)) is not None, metric


def test_targets_reflect_the_question():
    # Related parties come last in the notes, the staff costs note early (measured on two real
    # filings), so only ownership is read from the back.
    assert OWNERSHIP.scan_from_back and not EMPLOYEES.scan_from_back
    assert not TURNOVER.scan_from_back
    immediate = target_for(plan("ownership", focus="immediate_parent"))
    assert ("immediate parent", 3) in immediate.keywords
    assert ("immediate parent", 3) not in OWNERSHIP.keywords
    assert ("turnover", 3) in TURNOVER.keywords
    assert ("net assets", 3) in NET_ASSETS.keywords


# --- OCR text assembly and neighbours ---------------------------------------------------------


def box(x, y, text, h=10):
    return [[[x, y], [x + 50, y], [x + 50, y + h], [x, y + h]], text, 0.9]


def test_boxes_on_one_row_are_joined_left_to_right_and_rows_top_to_bottom():
    items = [
        box(300, 102, "6"),
        box(20, 200, "Notes"),
        box(20, 100, "Balance sheet"),
        box(180, 104, "......"),
    ]
    assert lines_from_boxes(items) == "Balance sheet ...... 6\nNotes"
    assert lines_from_boxes([]) == ""


def test_with_neighbours_adds_each_side_and_stays_inside_the_document():
    assert with_neighbours([1, 10], 10, 1) == [1, 2, 9, 10]
    assert with_neighbours([5], 10, 0) == [5]
    assert with_neighbours([4, 5], 10, 1) == [3, 4, 5, 6]


# --- (a) outline ------------------------------------------------------------------------------


def test_bookmark_section_runs_to_the_next_bookmark_at_the_same_or_a_higher_level(tmp_path):
    pages = [filler(n) for n in range(1, 15)]
    path, _ = make(
        tmp_path,
        pages,
        outline=[
            ("Strategic report", 2, 0),
            ("Notes to the financial statements", 5, 0),
            ("Accounting policies", 5, 1),
            ("Related party transactions", 8, 1),
            ("Other information", 12, 0),
        ],
    )
    run = OutlineStrategy().rank(context(path, OWNERSHIP))
    # The specific child bookmark wins over the broad notes section, and runs to the next
    # bookmark of its level or above ("Other information" at 12).
    assert run.section_pages == [8, 9, 10, 11]
    assert run.confident
    assert run.candidates[0].page == 8
    assert "bookmarks" in run.candidates[0].reason


def test_bookmark_section_to_the_last_page_when_nothing_follows(tmp_path):
    path, _ = make(
        tmp_path,
        [filler(n) for n in range(1, 8)],
        outline=[("Notes to the financial statements", 5, 0)],
    )
    assert OutlineStrategy().rank(context(path, EMPLOYEES)).section_pages == [5, 6, 7]


def contents_doc(tmp_path, cover_pages, entries):
    """cover_pages blank-ish pages, a contents page, then 12 filler pages."""
    pages = [filler(n) for n in range(1, cover_pages + 1)]
    pages.append(["CONTENTS", *entries])
    pages += [filler(100 + n) for n in range(12)]
    return pages


@pytest.mark.usefixtures("contents_at_any_length")
def test_contents_entry_with_no_end_page_runs_to_the_page_before_the_next_entry(tmp_path):
    pages = contents_doc(
        tmp_path,
        0,
        ["Strategic report 2", "Profit and loss account 4", "Balance sheet 6", "Notes 7 - 12"],
    )
    pages[3] = PROFIT_AND_LOSS  # printed page 4 = PDF page 4 (offset 0)
    path, _ = make(tmp_path, pages)
    run = OutlineStrategy().rank(context(path, TURNOVER))
    assert run.section_pages == [4, 5]  # to the page before the balance sheet at 6
    assert run.confident
    assert "contents page" in run.candidates[0].reason


@pytest.mark.usefixtures("contents_at_any_length")
def test_contents_page_numbers_are_matched_to_pdf_pages_whatever_the_offset(tmp_path):
    # A cover and the contents page come before printed page 1: PDF page = printed page + 2.
    entries = ["Strategic report 1", "Directors' report 2", "Balance sheet 3", "Notes 4 - 9"]
    pages = contents_doc(tmp_path, 1, entries)
    pages[4] = BALANCE_SHEET  # PDF page 5
    path, _ = make(tmp_path, pages)
    run = OutlineStrategy().rank(context(path, NET_ASSETS))
    assert run.confident
    assert run.candidates[0].page == 5


@pytest.mark.usefixtures("contents_at_any_length")
def test_contents_page_whose_titles_are_not_on_the_pages_is_not_trusted(tmp_path):
    pages = contents_doc(
        tmp_path, 0, ["Strategic report 2", "Balance sheet 4", "Notes 5 - 12"]
    )  # but no page has a "Balance sheet" heading
    path, _ = make(tmp_path, pages)
    run = OutlineStrategy().rank(context(path, NET_ASSETS))
    assert run.candidates and not run.confident
    assert any("could not be matched" in note for note in run.notes)


@pytest.mark.usefixtures("contents_at_any_length")
def test_contents_page_is_not_scored_as_an_answer(tmp_path):
    # The contents page names every heading; it must not outrank the real balance sheet.
    pages = contents_doc(tmp_path, 0, ["Strategic report 2", "Balance sheet 4", "Notes 5 - 12"])
    pages[3] = BALANCE_SHEET
    path, _ = make(tmp_path, pages)
    ctx = context(path, NET_ASSETS)
    OutlineStrategy().rank(ctx)  # records the contents page as one to skip
    run = TextLayerStrategy().rank(ctx)
    assert [c.page for c in run.candidates] == [4]


def test_no_bookmark_or_contents_entry_for_the_question_is_not_confident(tmp_path):
    path, _ = make(
        tmp_path,
        [filler(n) for n in range(1, 6)],
        outline=[("Strategic report", 2, 0), ("Chairman's statement", 3, 0)],
    )
    run = OutlineStrategy().rank(context(path, OWNERSHIP))
    assert not run.confident and not run.candidates and run.notes


@pytest.mark.usefixtures("contents_at_any_length")
def test_a_scanned_contents_page_is_read_by_ocr_from_the_first_pages(tmp_path):
    entries = ["Strategic report 2", "Balance sheet 4", "Notes 5 - 12"]
    pages = [filler(1), ["CONTENTS", *entries]] + [filler(n) for n in range(3, 14)]
    pages[4] = BALANCE_SHEET  # printed 4 -> PDF 5 (offset 1)
    path, engine = make(tmp_path, pages, scan=range(1, 14))
    ctx = context(path, NET_ASSETS, engine)
    run = OutlineStrategy().rank(ctx)
    assert run.confident and run.section_pages == [5]
    # Pages 1-2 to find the contents, then 4 and 5 to see where "Balance sheet" really is.
    assert run.pages_ocrd == [1, 2, 4, 5]
    assert engine.reads == 4


@pytest.mark.usefixtures("contents_at_any_length")
def test_a_scanned_contents_page_is_left_alone_when_there_is_no_ocr_engine(tmp_path):
    pages = [filler(1), ["CONTENTS", "A 2", "B 3", "C 4"]] + [filler(n) for n in range(3, 8)]
    path, _ = make(tmp_path, pages, scan=range(1, 8))
    run = OutlineStrategy().rank(context(path, OWNERSHIP, None))
    assert not run.confident and not run.pages_ocrd


@pytest.mark.parametrize(("length", "used"), [(100, False), (101, True)])
def test_a_contents_page_names_a_section_only_in_a_document_of_over_100_pages(
    tmp_path, length, used
):
    pages = [filler(n) for n in range(1, length + 1)]
    pages[0] = ["CONTENTS", "Strategic report 2", "Balance sheet 4", "Notes 5 - 12"]
    pages[3] = BALANCE_SHEET
    path, _ = make(tmp_path, pages)
    run = OutlineStrategy().rank(context(path, NET_ASSETS))
    assert (run.confident, run.section_pages) == ((True, [4]) if used else (False, []))
    assert any("more than 100 pages" in note for note in run.notes) is not used


def test_a_contents_page_not_used_for_a_section_is_still_never_scored(tmp_path):
    pages = contents_doc(tmp_path, 0, ["Strategic report 2", "Balance sheet 4", "Notes 5 - 12"])
    pages[3] = BALANCE_SHEET
    path, _ = make(tmp_path, pages)
    outcome = triage_pdf(path, NET_ASSETS, use_ocr=False)
    assert outcome.chosen_by == "text_layer"
    assert [c.page for c in outcome.candidates] == [4]


# --- (b) text layer ---------------------------------------------------------------------------


def test_text_layer_ranks_pages_by_keyword_score_and_ignores_pages_with_none(tmp_path):
    pages = [filler(1), ["The parent company is Acme"], OWNERSHIP_NOTE, filler(4)]
    path, _ = make(tmp_path, pages)
    run = TextLayerStrategy().rank(context(path, OWNERSHIP))
    assert [c.page for c in run.candidates] == [3, 2]
    assert run.candidates[0].score > run.candidates[1].score
    assert run.confident
    assert "ultimate parent" in run.candidates[0].reason


def test_text_layer_is_not_confident_without_a_strong_keyword(tmp_path):
    path, _ = make(tmp_path, [filler(1), ["The parent company is Acme"]])
    run = TextLayerStrategy().rank(context(path, OWNERSHIP))
    assert run.candidates and not run.confident


def test_text_layer_stays_inside_the_scope(tmp_path):
    pages = [OWNERSHIP_NOTE, filler(2), filler(3), OWNERSHIP_NOTE]
    path, _ = make(tmp_path, pages)
    run = TextLayerStrategy().rank(context(path, OWNERSHIP, scope=frozenset({2, 3, 4})))
    assert [c.page for c in run.candidates] == [4]
    assert run.scope == [2, 3, 4]


def test_text_layer_on_a_scan_says_there_is_nothing_to_scan(tmp_path):
    path, engine = make(tmp_path, [OWNERSHIP_NOTE, filler(2)], scan={1, 2})
    run = TextLayerStrategy().rank(context(path, OWNERSHIP, engine))
    assert not run.candidates and not run.confident
    assert engine.reads == 0


# --- (c) fast OCR -----------------------------------------------------------------------------


def test_ocr_reads_from_the_back_for_a_notes_question_and_stops_at_a_strong_hit(tmp_path):
    pages = [filler(n) for n in range(1, 11)]
    pages[6] = OWNERSHIP_NOTE  # page 7
    path, engine = make(tmp_path, pages, scan=range(1, 11))
    run = OcrStrategy().rank(context(path, OWNERSHIP, engine))
    assert run.confident and run.candidates[0].page == 7
    assert run.pages_ocrd == [7, 8, 9, 10]  # 10, 9, 8, then the hit at 7; 1-6 never read
    assert any("first strong hit" in note for note in run.notes)


def test_ocr_reads_from_the_front_for_a_statement_question(tmp_path):
    pages = [filler(n) for n in range(1, 11)]
    pages[2] = PROFIT_AND_LOSS  # page 3
    path, engine = make(tmp_path, pages, scan=range(1, 11))
    run = OcrStrategy().rank(context(path, TURNOVER, engine))
    assert run.candidates[0].page == 3 and run.pages_ocrd == [1, 2, 3]


def test_ocr_only_reads_image_pages(tmp_path):
    pages = [filler(1), filler(2), OWNERSHIP_NOTE, filler(4)]
    path, engine = make(tmp_path, pages, scan={4})
    run = OcrStrategy().rank(context(path, OWNERSHIP, engine))
    assert run.pages_ocrd == [4] and engine.reads == 1


def test_ocr_stops_at_the_page_budget_and_says_how_much_was_left_unread(tmp_path):
    path, engine = make(tmp_path, [filler(n) for n in range(1, 11)], scan=range(1, 11))
    run = OcrStrategy().rank(context(path, OWNERSHIP, engine, max_ocr_pages=4))
    assert engine.reads == 4 and not run.confident
    assert any("budget of 4" in note for note in run.notes)


def test_a_cancelled_triage_stops_before_the_next_ocr_page(tmp_path):
    path, engine = make(tmp_path, [filler(n) for n in range(1, 11)], scan=range(1, 11))
    cancel = threading.Event()

    class CancelsAfterThreeReads:
        def read(self, image):
            text = engine.read(image)
            if engine.reads == 3:
                cancel.set()  # the question was cancelled while the third page was being read
            return text

    inventory = inventory_pdf(path)
    reader = PageReader(path, inventory, CancelsAfterThreeReads(), cancel=cancel)
    ctx = TriageContext(inventory, reader, OWNERSHIP)
    with pytest.raises(Cancelled):
        OcrStrategy().rank(ctx)
    assert engine.reads == 3  # the page under way finished; nothing new was started


def test_a_cancelled_header_scan_stops_too(tmp_path):
    path, engine = make(tmp_path, [filler(n) for n in range(1, 4)], scan=range(1, 4))
    cancel = threading.Event()
    cancel.set()
    inventory = inventory_pdf(path)
    reader = PageReader(path, inventory, engine, cancel=cancel)
    with pytest.raises(Cancelled):
        reader.header(1)
    assert engine.strip_reads == 0


def test_triage_without_a_cancel_event_runs_as_before(tmp_path):
    path, engine = make(tmp_path, [filler(1), OWNERSHIP_NOTE], scan={2})
    outcome = triage_pdf(path, OWNERSHIP, engine=engine)
    assert outcome.found


def test_a_page_read_once_is_not_read_again(tmp_path):
    path, engine = make(tmp_path, [filler(n) for n in range(1, 7)], scan=range(1, 7))
    ctx = context(path, OWNERSHIP, engine)
    OcrStrategy().rank(ctx)
    again = OcrStrategy().rank(ctx)
    assert engine.reads == 6 and again.pages_ocrd == []


def test_ocr_without_an_engine_says_so(tmp_path):
    path, _ = make(tmp_path, [filler(1), filler(2)], scan={1, 2})
    run = OcrStrategy().rank(context(path, OWNERSHIP, None))
    assert not run.candidates and not run.confident
    assert any("no OCR engine" in note for note in run.notes)


# --- the chain --------------------------------------------------------------------------------


def test_a_big_section_narrows_the_scan_to_its_pages(tmp_path):
    pages = [filler(n) for n in range(1, 15)]
    pages[1] = OWNERSHIP_NOTE  # a decoy outside the notes section, page 2
    pages[11] = OWNERSHIP_NOTE[1:]  # the answer, page 12
    path, _ = make(tmp_path, pages, outline=[("Notes to the financial statements", 7, 0)])
    outcome = triage_pdf(path, OWNERSHIP, use_ocr=False)
    assert outcome.chosen_by == "text_layer"
    assert outcome.candidates[0].page == 12
    assert outcome.runs[1].scope == list(range(7, 15))
    assert outcome.pages == [11, 12, 13]


def test_nothing_inside_the_section_widens_to_the_whole_document(tmp_path):
    pages = [filler(n) for n in range(1, 11)]
    pages[2] = OWNERSHIP_NOTE  # page 3, outside the section
    path, _ = make(tmp_path, pages, outline=[("Notes to the financial statements", 5, 0)])
    outcome = triage_pdf(path, OWNERSHIP, use_ocr=False)
    assert outcome.chosen_by == "text_layer" and outcome.candidates[0].page == 3
    assert [r.scope is None for r in outcome.runs] == [True, False, False, True]
    assert "whole document" in outcome.runs[-1].notes[0]


def test_nothing_anywhere_falls_back_to_the_start_of_the_section(tmp_path):
    path, _ = make(
        tmp_path,
        [filler(n) for n in range(1, 11)],
        outline=[("Notes to the financial statements", 5, 0)],
    )
    outcome = triage_pdf(path, OWNERSHIP, use_ocr=False)
    assert outcome.chosen_by == "outline"
    assert outcome.pages == [4, 5, 6, 7, 8]  # first three pages of the section (5-7) and neighbours
    assert any("best guess" in note for note in outcome.notes)


def test_no_ocr_on_a_scan_finds_nothing_and_says_why(tmp_path):
    path, _ = make(tmp_path, [OWNERSHIP_NOTE, filler(2)], scan={1, 2})
    outcome = triage_pdf(path, OWNERSHIP, use_ocr=False)
    assert not outcome.found and outcome.chosen_by is None
    assert outcome.ocr_pages == [] and outcome.notes


def test_a_single_strategy_can_be_run_alone(tmp_path):
    pages = [filler(1), OWNERSHIP_NOTE]
    path, engine = make(tmp_path, pages)
    outcome = triage_pdf(path, OWNERSHIP, strategies=[TextLayerStrategy()], engine=engine)
    assert [r.strategy for r in outcome.runs] == ["text_layer"]
    assert outcome.pages == [1, 2]


def test_the_outcome_reports_ocr_time_and_pages_and_renders(tmp_path):
    pages = [filler(n) for n in range(1, 7)]
    pages[4] = OWNERSHIP_NOTE
    path, engine = make(tmp_path, pages, scan=range(1, 7))
    outcome = triage_pdf(path, OWNERSHIP, engine=engine)
    assert outcome.ocr_pages == sorted(outcome.ocr_pages) and outcome.ocr_pages
    assert outcome.ocr_seconds >= 0 and outcome.seconds >= outcome.ocr_seconds
    text = render_outcome(outcome)
    assert "Pages to extract" in text and "[fast_ocr]" in text


# Ten documents, each with the page that holds the answer. Done when: the chain picks the right
# page in 8 of 10. They are built by me to cover the ways a real filing differs (digital or
# scanned, bookmarked or not, contents page or not, printed numbers shifted or not), so they show
# the chain does what it should on those shapes, not how it generalises: the 8.x evals do that.


@dataclass
class Case:
    name: str
    pages: list[list[str]]
    target: object
    answer: int
    chosen_by: str
    scan: set[int] = field(default_factory=set)
    outline: list | None = None
    # Stands for a document long enough for its contents page to be used.
    long_document: bool = False


def _pages(count: int, **special: list[str]) -> list[list[str]]:
    """`count` filler pages, with page N replaced by the lines in pN=..."""
    pages = [filler(n) for n in range(1, count + 1)]
    for key, lines in special.items():
        pages[int(key[1:]) - 1] = lines
    return pages


CASES = [
    Case(
        "bookmarked notes, answer inside",
        _pages(14, p12=OWNERSHIP_NOTE[1:]),
        OWNERSHIP,
        12,
        "text_layer",
        outline=[("Strategic report", 2, 0), ("Notes to the financial statements", 7, 0)],
    ),
    Case(
        "contents page, one-page statement",
        _pages(
            14,
            p2=["CONTENTS", "Strategic report 3", "Profit and loss account 5", "Balance sheet 6"]
            + ["Notes to the financial statements 7 - 14"],
            p5=PROFIT_AND_LOSS,
        ),
        TURNOVER,
        5,
        "outline",
        long_document=True,
    ),
    Case(
        "contents page, printed numbers shifted by two",
        _pages(
            14,
            p2=["CONTENTS", "Strategic report 1", "Directors' report 2", "Balance sheet 3"]
            + ["Notes to the financial statements 4 - 9"],
            p5=BALANCE_SHEET,
        ),
        NET_ASSETS,
        5,
        "outline",
        long_document=True,
    ),
    Case(
        "digital, no outline, ownership", _pages(8, p6=OWNERSHIP_NOTE), OWNERSHIP, 6, "text_layer"
    ),
    Case(
        "digital, no outline, directors",
        _pages(8, p3=DIRECTORS_REPORT),
        OFFICERS,
        3,
        "text_layer",
    ),
    Case(
        "scanned, no contents, notes at the back",
        _pages(10, p8=OWNERSHIP_NOTE),
        OWNERSHIP,
        8,
        "fast_ocr",
        scan=set(range(1, 11)),
    ),
    Case(
        "scanned, no contents, statement near the front",
        _pages(10, p4=PROFIT_AND_LOSS),
        TURNOVER,
        4,
        "fast_ocr",
        scan=set(range(1, 11)),
    ),
    Case(
        "scanned with a scanned contents page, shifted by one",
        _pages(
            13,
            p2=["CONTENTS", "Directors' report 2", "Balance sheet 4", "Notes 5 - 12"],
            p5=BALANCE_SHEET,
        ),
        NET_ASSETS,
        5,
        "outline",
        scan=set(range(1, 14)),
        long_document=True,
    ),
    Case(
        "digital front, scanned notes",
        _pages(10, p3=["Directors' report", "The parent company is Acme"], p9=OWNERSHIP_NOTE),
        OWNERSHIP,
        9,
        "fast_ocr",
        scan={7, 8, 9, 10},
    ),
    Case(
        "unrelated bookmarks, employees note",
        _pages(10, p2=["Our employees are our strength"], p8=EMPLOYEE_NOTE),
        EMPLOYEES,
        8,
        "text_layer",
        outline=[("Strategic report", 2, 0), ("Balance sheet", 5, 0)],
    ),
]


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_the_chain_picks_the_answer_page(tmp_path, request, case):
    if case.long_document:
        request.getfixturevalue("contents_at_any_length")
    path, engine = make(tmp_path, case.pages, scan=case.scan, outline=case.outline)
    outcome = triage_pdf(path, case.target, engine=engine)
    assert outcome.candidates and outcome.candidates[0].page == case.answer, render_outcome(outcome)
    assert case.answer in outcome.pages
    assert outcome.chosen_by == case.chosen_by, render_outcome(outcome)
    # What was read by OCR is only what the scan needed: never the whole document.
    if case.scan:
        assert len(outcome.ocr_pages) < len(case.pages)


# --- the real OCR engine ----------------------------------------------------------------------


def test_real_ocr_finds_the_note_on_a_scanned_page(tmp_path):
    pytest.importorskip("rapidocr_onnxruntime")
    pages = [
        ["ACME TRADING LIMITED", "Annual report for the year ended 31 December 2012"],
        ["Notes to the financial statements", "Ultimate parent undertaking"]
        + ["The ultimate controlling party is Acme Holdings plc"],
    ]
    path = build_pdf(tmp_path / "scan.pdf", pages, scan={1, 2})
    outcome = triage_pdf(path, OWNERSHIP)  # the default engine: RapidOCR
    assert outcome.chosen_by == "fast_ocr"
    assert outcome.candidates[0].page == 2
    assert outcome.ocr_seconds > 0
