"""What an inline-XBRL (iXBRL) accounts file holds, and the figures read out of it (6.4).

An iXBRL file is the accounts as an XHTML page in which each number is also tagged with the
concept it is (e.g. TurnoverRevenue), the period it covers and its unit. Reading the tags needs no
OCR and no layout analysis, so it is the fast path for financial questions.
"""

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field


class FactPeriod(BaseModel):
    start: date | None = Field(description="None for an instant, such as a balance sheet date")
    end: date = Field(description="the instant, or the last day of the period (inclusive)")

    @property
    def is_instant(self) -> bool:
        return self.start is None


class IxbrlFact(BaseModel):
    """One tagged number, already scaled and signed: what a reader of the page sees as 1,234 under
    a scale of thousands is 1234000 here, and a loss is negative."""

    # The concept's local name without the taxonomy prefix, e.g. "TurnoverRevenue". Prefixes are
    # whatever the preparer chose (ns5, core, uk-core), so the namespace is kept separately.
    concept: str
    # Namespace URI of the concept: tells FRC's UK taxonomy from IFRS or a company's own extension.
    taxonomy: str
    value: Decimal
    # "GBP", "EUR", "pure" (a ratio) or "shares"; None if the unit could not be read.
    unit: str | None = None
    # Digits of precision the preparer claims (0 = whole pounds, -3 = thousands); None = exact.
    decimals: int | None = None
    period: FactPeriod
    # Axis -> member for a fact about a part of the company (a share class, a component of equity).
    # Empty for the company's own headline figure.
    dimensions: dict[str, str] = Field(default_factory=dict)

    # True when the page prints the number as a negative (in brackets, or after a minus sign that
    # is outside the tag). A positive `value` with this set means the preparer left the sign off
    # the tag, so the tag and the printed accounts disagree (seen in real filings).
    printed_negative: bool = False

    @property
    def is_headline(self) -> bool:
        return not self.dimensions


class IxbrlReport(BaseModel):
    """The tagged content of one accounts file.

    Deliberately holds no names of people: the file tags its directors, secretaries and auditors,
    and those are left unread (PLAN rule 7).
    """

    company_number: str | None = None
    company_name: str | None = None
    # The period the report says it covers, from its own tags, else from the numbers' contexts.
    period_start: date | None = None
    period_end: date | None = None
    balance_sheet_date: date | None = None
    # The report's own "dormant company" flag, when it has one.
    dormant: bool | None = None
    # The accounts carry a statement that the directors chose not to deliver a profit and loss
    # account (s.444(5A) Companies Act 2006): the figure is not in the filing at all.
    profit_and_loss_not_delivered: bool = False
    facts: list[IxbrlFact] = Field(default_factory=list)
    # Distinct namespaces of the numeric facts (the taxonomy and its year).
    taxonomies: list[str] = Field(default_factory=list)
    # Facts or contexts that could not be read, one line each. Never guessed at: a value that
    # could not be read is absent from `facts`.
    problems: list[str] = Field(default_factory=list)


FigureStatus = Literal["found", "not_in_filing", "not_tagged"]
FigureRole = Literal["current", "previous", "other"]


class FigureValue(BaseModel):
    concept: str
    value: Decimal
    unit: str | None = None
    period_start: date | None = None
    period_end: date
    # current = the period this filing is about; previous = the comparative column, the most
    # recent earlier period (which is not always a full year: a first period can be long or short).
    role: FigureRole


class FigureResult(BaseModel):
    """One metric read from one filing's tags.

    found          the tagged values are in `values`, newest period first.
    not_in_filing  the filing itself says the figure is not there (dormant, or the directors chose
                   not to deliver a profit and loss account): the PDF will not have it either, so
                   there is no point in reading it.
    not_tagged     the tags do not give the figure (not tagged, no tag for this metric, or two
                   tagged values disagree): read the PDF.
    """

    metric: str
    status: FigureStatus
    values: list[FigureValue] = Field(default_factory=list)
    reason: str

    @property
    def needs_pdf(self) -> bool:
        return self.status == "not_tagged"


class FilingFigures(BaseModel):
    """What one selected filing's iXBRL says about the question's metric."""

    transaction_id: str
    # The date the filing speaks about (accounts' made-up date), as chosen by filing selection.
    as_at: date
    # The period the iXBRL says it covers, when it says.
    report_period_end: date | None = None
    # None when the iXBRL could not be read at all; `error` says why.
    result: FigureResult | None = None
    # The values of `result` that fall in the question's period (see values_for_period).
    matched: list[FigureValue] = Field(default_factory=list)
    error: str | None = None

    @property
    def needs_pdf(self) -> bool:
        return self.result is None or self.result.needs_pdf
