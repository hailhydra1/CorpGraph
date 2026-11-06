import pypdfium2 as pdfium
import pytest
from pdf_builders import BALANCE, CONTENTS, COVER, NOTES, build_pdf

from corpgraph.filings.inventory import (
    _ranges,
    inventory_pdf,
    parse_contents_page,
    render_inventory,
)

TITLES = [
    "Company information",
    "Strategic report",
    "Directors' report",
    "Balance sheet",
    "Notes to the financial statements",
]


@pytest.fixture
def digital(tmp_path):
    """A digital accounts PDF: cover, contents, balance sheet, notes, with bookmarks."""
    return build_pdf(
        tmp_path / "digital.pdf",
        [COVER, CONTENTS, BALANCE, NOTES],
        outline=[
            ("Balance sheet", 3, 0),
            ("Notes", 4, 0),
            ("Related parties", 4, 1),
        ],
        landscape_pages={3},
    )


@pytest.fixture
def scanned(tmp_path):
    """The same document as a scan: every page is a picture, there is no text layer."""
    return build_pdf(
        tmp_path / "scanned.pdf",
        [COVER, CONTENTS, BALANCE, NOTES],
        scan={1, 2, 3, 4},
    )


# --- digital fixture -------------------------------------------------------------------------


def test_digital_pdf_page_facts(digital):
    inv = inventory_pdf(digital)
    assert inv.page_count == 4
    assert [p.number for p in inv.pages] == [1, 2, 3, 4]
    assert inv.text_pages == [1, 2, 3, 4]
    assert inv.image_only_pages == []
    assert not inv.is_scanned
    assert all(p.has_text_layer and p.text_chars >= 20 for p in inv.pages)


def test_page_sizes_are_recorded_per_page(digital):
    inv = inventory_pdf(digital)
    sizes = [(p.width, p.height) for p in inv.pages]
    # A4 is 595 x 842 pt; page 3 was made landscape.
    assert sizes[0] == pytest.approx((595.3, 841.9), abs=0.2)
    assert sizes[2] == pytest.approx((841.9, 595.3), abs=0.2)


def test_outline_is_read_with_levels_and_pages(digital):
    inv = inventory_pdf(digital)
    assert [(o.title, o.level, o.page) for o in inv.outline] == [
        ("Balance sheet", 0, 3),
        ("Notes", 0, 4),
        ("Related parties", 1, 4),
    ]


def test_contents_page_is_found_and_parsed(digital):
    inv = inventory_pdf(digital)
    assert inv.contents_page is not None
    assert inv.contents_page.page == 2
    got = [(e.title, e.printed_page, e.printed_end_page) for e in inv.contents_page.entries]
    assert got == [
        ("Company information", 1, None),
        ("Strategic report", 2, None),
        ("Directors' report", 3, 4),
        ("Balance sheet", 6, None),
        ("Notes to the financial statements", 7, 14),
    ]


def test_digital_pdf_without_bookmarks_says_so(tmp_path):
    path = build_pdf(tmp_path / "plain.pdf", [COVER, BALANCE])
    inv = inventory_pdf(path)
    assert inv.outline == []
    assert "The PDF has no bookmarks." in inv.notes
    assert "No contents page found in the first pages." in inv.notes


# --- scanned fixture -------------------------------------------------------------------------


def test_scanned_pdf_has_no_text_layer_on_any_page(scanned):
    inv = inventory_pdf(scanned)
    assert inv.page_count == 4
    assert inv.is_scanned
    assert inv.text_pages == []
    assert inv.image_only_pages == [1, 2, 3, 4]
    assert all(p.text_chars == 0 for p in inv.pages)
    # The picture is really there, so the size is still known (it is what OCR will render).
    assert inv.pages[0].width == pytest.approx(595.3, abs=0.2)


def test_scanned_pdf_cannot_have_its_contents_read_without_ocr(scanned):
    inv = inventory_pdf(scanned)
    assert inv.contents_page is None
    assert inv.outline == []
    assert any("can only be found by OCR" in note for note in inv.notes)
    assert any("Pages 1-4" in note for note in inv.notes)


def test_mixed_pdf_marks_only_the_scanned_pages(tmp_path):
    path = build_pdf(tmp_path / "mixed.pdf", [COVER, CONTENTS, BALANCE, NOTES], scan={1, 3})
    inv = inventory_pdf(path)
    assert inv.text_pages == [2, 4]
    assert inv.image_only_pages == [1, 3]
    assert not inv.is_scanned
    # The contents page has text, so it is still found even though page 1 is a scan.
    assert inv.contents_page is not None and inv.contents_page.page == 2


def test_stray_characters_do_not_make_a_text_layer(tmp_path):
    path = build_pdf(tmp_path / "stamp.pdf", [["Page 3"], BALANCE])
    inv = inventory_pdf(path)
    assert inv.pages[0].text_chars == 5
    assert inv.image_only_pages == [1]
    # The cut-off is a parameter.
    assert inventory_pdf(path, min_text_chars=3).image_only_pages == []


# --- contents detection ----------------------------------------------------------------------


def test_contents_with_page_numbers_on_their_own_lines():
    # pdfium sometimes puts the number on the line after the title.
    text = (
        "CONTENTS\r\nPage\r\nCompany information\r\n1\r\nDirectors' report\r\n2 - 3\r\nNotes\r\n8"
    )
    contents = parse_contents_page(2, text)
    assert contents is not None
    assert [(e.title, e.printed_page, e.printed_end_page) for e in contents.entries] == [
        ("Company information", 1, None),
        ("Directors' report", 2, 3),
        ("Notes", 8, None),
    ]


def test_contents_with_dot_leaders_and_other_headings():
    text = "Table of Contents\nReport ........ 1\nBalance sheet . . . 4\nNotes 5 to 9"
    contents = parse_contents_page(1, text)
    assert contents is not None
    assert [(e.title, e.printed_page, e.printed_end_page) for e in contents.entries] == [
        ("Report", 1, None),
        ("Balance sheet", 4, None),
        ("Notes", 5, 9),
    ]
    assert parse_contents_page(1, text.replace("Table of Contents", "INDEX")) is not None


def test_a_page_without_a_contents_heading_is_not_a_contents_page():
    # Labels with numbers at the end of the line, as on a balance sheet.
    text = "Balance sheet\nFixed assets 12\nCurrent assets 14\nCreditors 16\nNet assets 18"
    assert parse_contents_page(3, text) is None


def test_thousands_groups_are_not_page_numbers():
    text = "CONTENTS\nCash at bank 1,234\nDebtors 5,678\nStock 9,012\nCreditors 3,456"
    assert parse_contents_page(1, text) is None


def test_too_few_entries_is_not_a_contents_page():
    assert parse_contents_page(1, "CONTENTS\nReport 1\nNotes 4") is None


def test_page_numbers_going_backwards_is_not_a_contents_page():
    assert parse_contents_page(1, "CONTENTS\nReport 5\nNotes 3\nBalance sheet 1") is None


def test_a_word_containing_contents_is_not_a_heading():
    text = "Contents of the notes\nReport 1\nNotes 4\nBalance sheet 6"
    assert parse_contents_page(1, text) is None


def test_contents_page_after_the_first_pages_is_ignored(tmp_path):
    filler = [COVER] * 5
    path = build_pdf(tmp_path / "late.pdf", [*filler, CONTENTS])
    assert inventory_pdf(path).contents_page is None
    assert inventory_pdf(path, contents_scan_pages=6).contents_page is not None


# --- errors and rendering --------------------------------------------------------------------


def test_a_file_that_is_not_a_pdf_raises(tmp_path):
    path = tmp_path / "not.pdf"
    path.write_bytes(b"<html>not a pdf</html>")
    with pytest.raises(pdfium.PdfiumError):
        inventory_pdf(path)


def test_ranges():
    assert _ranges([1, 2, 3, 5, 7, 8]) == "1-3, 5, 7-8"
    assert _ranges([4]) == "4"


def test_render_of_digital_and_scanned(digital, scanned):
    text = render_inventory(inventory_pdf(digital))
    assert "Pages: 4" in text
    assert "Text layer: 4 pages (1-4)" in text
    assert "Contents page: PDF page 2" in text
    assert "Notes to the financial statements  ->  printed page 7-14" in text
    assert "Related parties  ->  page 4" in text

    text = render_inventory(inventory_pdf(scanned))
    assert "scanned: every page needs OCR" in text
    assert "Contents page" not in text
