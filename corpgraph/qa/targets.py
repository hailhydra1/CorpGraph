"""What to look for in a set of accounts, for each kind of question.

Two lists per question: section titles (what a bookmark or a contents line would call the part
of the document that holds the answer) and keywords with weights (what the answer page says).
Page text is compared with all spaces and punctuation removed (`collapse`): OCR often drops the
space between words, and "ultimate parent" must still be found in "ultimateparent".

The weights are judgement, not measurement: 3 is a phrase that says the page is about this
(e.g. "ultimate parent", "turnover"), 2 is a statement heading or a close synonym, 1 is a word
that supports it. A page needs `min_score` to count as found. The 8.x evals measure page recall
on real filings and are where these get tuned.
"""

import re
from dataclasses import dataclass

from corpgraph.models.qa import QuestionPlan


def collapse(text: str) -> str:
    """Lower-case letters and digits only, so matching ignores spacing, punctuation and case."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


@dataclass(frozen=True)
class TriageTarget:
    label: str
    # Section titles in the order of how specific they are; a bookmark or contents line that
    # contains one counts as the section.
    titles: tuple[str, ...]
    # Broader sections the answer is somewhere inside ("Notes to the financial statements").
    generic_titles: tuple[str, ...]
    keywords: tuple[tuple[str, int], ...]
    min_score: int = 3
    # True when the section has a real title that opens its page (a statement, the directors'
    # report), so a page that starts with the title is that section. Not for ownership or events:
    # their phrases ("parent company", "dormant") start ordinary sentences as well.
    use_headings: bool = False
    # True for what accounts put in the notes at the back (ultimate parent, employee numbers):
    # an OCR scan then reads from the last page backwards. A heuristic, tested in 8.3.
    scan_from_back: bool = False


_NOTES = (
    "notes to the financial statements",
    "notes to the accounts",
    "notes forming part of the financial statements",
    "notes to the consolidated financial statements",
    "notes to the group financial statements",
)
_PROFIT_AND_LOSS = (
    "profit and loss account",
    "income statement",
    "statement of comprehensive income",
    "statement of total comprehensive income",
    "statement of profit or loss",
)
_BALANCE_SHEET = ("balance sheet", "statement of financial position")
_PL_HEADINGS = tuple((title, 2) for title in _PROFIT_AND_LOSS)
_BS_HEADINGS = tuple((title, 2) for title in _BALANCE_SHEET)
# Lines that are on a profit and loss page whatever the metric: they tell a statement apart
# from a strategic report that merely mentions the figure.
_PL_LINES = (
    ("cost of sales", 1),
    ("gross profit", 1),
    ("administrative expenses", 1),
    ("operating profit", 1),
)

_FINANCIAL: dict[str, tuple[tuple[str, ...], tuple[tuple[str, int], ...], bool]] = {
    # metric: (section titles, keywords, scan from the back)
    "turnover": (
        _PROFIT_AND_LOSS,
        (("turnover", 3), ("revenue", 2), *_PL_HEADINGS, *_PL_LINES),
        False,
    ),
    "gross_profit": (
        _PROFIT_AND_LOSS,
        (("gross profit", 3), ("turnover", 1), ("cost of sales", 1), *_PL_HEADINGS),
        False,
    ),
    "operating_profit": (
        _PROFIT_AND_LOSS,
        (
            ("operating profit", 3),
            ("profit from operations", 3),
            ("gross profit", 1),
            *_PL_HEADINGS,
        ),
        False,
    ),
    "profit_before_tax": (
        _PROFIT_AND_LOSS,
        (
            ("profit before tax", 3),
            ("profit before taxation", 3),
            ("profit/(loss) before tax", 3),
            ("profit/(loss) before taxation", 3),
            ("loss before tax", 3),
            ("loss before taxation", 3),
            ("profit on ordinary activities before tax", 3),
            ("operating profit", 1),
            *_PL_HEADINGS,
        ),
        False,
    ),
    "profit_after_tax": (
        _PROFIT_AND_LOSS,
        (
            ("profit for the year", 3),
            ("profit/(loss) for the year", 3),
            ("profit for the financial year", 3),
            ("loss for the year", 3),
            ("loss for the financial year", 3),
            ("profit after tax", 3),
            ("operating profit", 1),
            *_PL_HEADINGS,
        ),
        False,
    ),
    "net_assets": (
        _BALANCE_SHEET,
        (
            ("net assets", 3),
            ("total assets less current liabilities", 2),
            ("net current assets", 1),
            ("capital and reserves", 1),
            *_BS_HEADINGS,
        ),
        False,
    ),
    "total_assets": (
        _BALANCE_SHEET,
        (
            ("total assets", 3),
            ("fixed assets", 1),
            ("current assets", 1),
            *_BS_HEADINGS,
        ),
        False,
    ),
    "cash": (
        _BALANCE_SHEET + ("cash flow statement",),
        (
            ("cash at bank and in hand", 3),
            ("cash and cash equivalents", 3),
            ("cash at bank", 3),
            ("cash flow statement", 2),
            *_BS_HEADINGS,
        ),
        False,
    ),
    "employees": (
        ("employees", "staff costs"),
        (
            ("average number of employees", 3),
            ("average monthly number", 3),
            ("number of employees", 2),
            ("staff costs", 2),
            ("employees", 1),
        ),
        # From the front: the staff costs note comes early in the notes (the 10th-11th notes
        # page in both real filings checked), unlike related parties, which come last.
        False,
    ),
    "other": ((), (("notes to the financial statements", 1),), False),
}

_OWNERSHIP_TITLES = (
    "ultimate parent",
    "ultimate controlling party",
    "controlling party",
    "parent undertaking",
    "parent company",
    "related party",
)
_OWNERSHIP_KEYWORDS = (
    ("ultimate parent", 3),
    ("ultimate controlling party", 3),
    ("ultimate holding company", 3),
    ("controlling party", 2),
    ("parent undertaking", 2),
    ("largest group", 2),
    ("smallest group", 2),
    ("parent company", 1),
    ("related party", 1),
)


FINANCIAL_MIN_SCORE = 6


def target_for(plan: QuestionPlan) -> TriageTarget | None:
    """What to look for to answer `plan` from the accounts, or None when accounts cannot help
    (the plan is not answerable, or the question is of the kind the filings do not cover)."""
    if not plan.answerable_in_principle:
        return None
    if plan.intent == "financial_figure":
        titles, keywords, from_back = _FINANCIAL[plan.metric or "other"]
        return TriageTarget(
            label=f"financial figure: {plan.metric or 'other'}",
            titles=titles,
            generic_titles=_NOTES,
            keywords=keywords,
            # A statement page has its heading (6) plus several statement lines; a paragraph in
            # the strategic report that mentions "revenue" twice scores 4-5 and must not count.
            min_score=FINANCIAL_MIN_SCORE,
            use_headings=True,
            scan_from_back=from_back,
        )
    if plan.intent == "ownership":
        focus = plan.ownership_focus or "any_owner"
        extra = (
            (("immediate parent", 3), ("immediate controlling party", 3))
            if (focus == "immediate_parent")
            else ()
        )
        return TriageTarget(
            label=f"ownership: {focus}",
            titles=_OWNERSHIP_TITLES,
            generic_titles=_NOTES,
            keywords=(*extra, *_OWNERSHIP_KEYWORDS),
            scan_from_back=True,
        )
    if plan.intent == "officers":
        return TriageTarget(
            label="officers",
            titles=("directors report", "report of the directors"),
            generic_titles=("directors", "company information"),
            keywords=(
                ("directors who held office", 3),
                ("directors who served", 3),
                ("directors of the company", 2),
                ("directors report", 2),
                ("report of the directors", 2),
                ("the directors", 1),
                ("company secretary", 1),
            ),
            use_headings=True,
        )
    if plan.intent == "address":
        return TriageTarget(
            label="address",
            titles=("company information", "registered office"),
            generic_titles=("directors report",),
            keywords=(
                ("registered office", 3),
                ("company information", 1),
                ("registered number", 1),
            ),
            use_headings=True,
        )
    if plan.intent == "status_event":
        return TriageTarget(
            label="status event",
            titles=("going concern", "directors report"),
            generic_titles=_NOTES,
            keywords=(
                ("ceased trading", 3),
                ("dormant", 2),
                ("liquidation", 2),
                ("administration", 2),
                ("dissolved", 2),
                ("going concern", 1),
            ),
        )
    return None


# A page that opens with the section's own title is that section; a page that merely mentions
# the title (a note about tax, a glossary, the strategic report) is not. Measured on two real
# scanned filings: keyword counts alone ranked the true income statement 28th of 236 for
# "profit before tax"; adding this ranked it 4th (see EVALS.md 6.2 tuning).
HEADING_LINES = 4
# The title may start this many characters into the line ("Group ", "Consolidated ", "21. ") ...
HEADING_LEAD = 12
# ... and the line may run on this many characters past it ("/(loss)", "continued").
HEADING_TAIL = 25
HEADING_WEIGHT = 6


def heading_hit(text: str, titles: tuple[str, ...]) -> str | None:
    """The title that one of the first lines of `text` is a heading for, or None.

    A heading is a short line (the title plus at most HEADING_TAIL more characters) in which the
    title starts within HEADING_LEAD characters of the start. Lines with no letters (a printed
    page number) are not counted, and nothing is compared with spaces or punctuation.
    """
    lines = [
        c for line in text.splitlines() if len(c := collapse(line)) >= 3 and re.search("[a-z]", c)
    ]
    wanted = [(title, collapse(title)) for title in titles]
    for line in lines[:HEADING_LINES]:
        for title, collapsed in wanted:
            at = line.find(collapsed)
            if 0 <= at <= HEADING_LEAD and len(line) <= at + len(collapsed) + HEADING_TAIL:
                return title
    return None


def score_page(text: str, target: TriageTarget) -> tuple[int, list[str]]:
    """How strongly a page is about `target`: keyword matches, plus HEADING_WEIGHT when the page
    opens with one of the target's section titles. Returns the score and what matched."""
    score, matched = score_text(text, target.keywords)
    title = heading_hit(text, target.titles) if target.use_headings else None
    if title:
        score += HEADING_WEIGHT
        matched = [f"heading '{title}'", *matched]
    return score, matched


def score_text(
    text: str, keywords: tuple[tuple[str, int], ...], *, cap: int = 2
) -> tuple[int, list[str]]:
    """How strongly `text` is about the keywords, and which ones matched.

    Each keyword adds its weight once per occurrence, at most `cap` times: a page that says
    "turnover" ten times is no more a profit and loss account than one that says it twice, and
    the variety of matched lines is what tells a statement from a paragraph of prose.
    """
    collapsed = collapse(text)
    score = 0
    matched: list[str] = []
    for phrase, weight in keywords:
        count = collapsed.count(collapse(phrase))
        if count:
            score += weight * min(count, cap)
            matched.append(phrase)
    return score, matched
