"""One labelled question of the evaluation dataset (8.1).

A case says what a correct answer is AND where it is: the filing and the PDF page. The page is what
8.2 uses to measure page-selection recall, so a case read off a filing must carry it.
"""

import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from corpgraph.models.answer import AnswerMethod, AnswerStatus

QuestionType = Literal[
    "current_ownership",
    "historical_ownership",
    "financial_figure",
    "officers_at_date",
    "status_event",
    "unanswerable",
]
# Why an `unanswerable` question has no answer (the plan's three examples, plus the two refusals
# the pipeline makes on principle).
UnanswerableKind = Literal[
    "quarterly",  # a quarterly or monthly figure: UK filings are annual
    "no_pnl",  # the company delivered no profit and loss account
    "before_incorporation",  # a period before the company existed
    "person_centric",  # about a named person's other roles (PLAN rule 7)
    "future",  # a forecast or a period that has not happened
]
# filing_page  read off a page of a filing (transaction id, PDF page and quote required)
# ixbrl        read off the tags of an accounts file (transaction id required, no page)
# register     read off a Companies House register as it stood on `register_snapshot` (no page)
EvidenceKind = Literal["filing_page", "ixbrl", "register"]
Split = Literal["dev", "test"]

DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
COMPANY_NUMBER = re.compile(r"^[A-Z0-9]{8}$")

# An unanswerable question ends in one of these statuses; `answered` is for everything else.
REFUSAL_STATUSES = {"not_answerable", "not_in_filing", "refused", "not_found"}


class Evidence(BaseModel):
    kind: EvidenceKind
    # The filing (Companies House transaction id) and the date its accounts are made up to.
    transaction_id: str | None = None
    made_up_date: str | None = None
    # Position in the PDF (what the viewer counts), not the number printed on the page.
    page: int | None = None
    # Text copied from the page or the file, as the reader sees it.
    quote: str | None = None
    # For `register`: which register (source), and the day it was read.
    source: Literal["officers", "pscs", "profile", "charges", "insolvency"] | None = None
    register_snapshot: str | None = None

    @model_validator(mode="after")
    def _complete(self) -> "Evidence":
        if self.kind == "filing_page":
            missing = [
                name
                for name in ("transaction_id", "made_up_date", "page", "quote")
                if not getattr(self, name)
            ]
            if missing:
                raise ValueError(f"a filing_page evidence needs {', '.join(missing)}")
            if self.page is not None and self.page < 1:
                raise ValueError("page counts from 1")
        elif self.kind == "ixbrl":
            if not (self.transaction_id and self.made_up_date):
                raise ValueError("an ixbrl evidence needs transaction_id and made_up_date")
            if self.page is not None:
                raise ValueError("an ixbrl evidence has no page")
        else:
            if not (self.source and self.register_snapshot):
                raise ValueError("a register evidence needs source and register_snapshot")
            if self.transaction_id or self.page:
                raise ValueError("a register evidence names no filing or page")
        for name in ("made_up_date", "register_snapshot"):
            value = getattr(self, name)
            if value is not None and not DATE.match(value):
                raise ValueError(f"{name} must be YYYY-MM-DD")
        return self


class Verification(BaseModel):
    """How the label was checked, said plainly so nobody has to guess what 'verified' means."""

    # page_image    the page was rendered and read by eye; the quote and page come from that
    # register      compared with the register read on the snapshot date (not independent of
    #               the API the pipeline uses: it checks the logic, not the data)
    # filing_text   the filing itself states it (e.g. a dormant company's statement)
    # by_definition the question cannot have an answer whatever any filing says (a quarterly
    #               figure from annual accounts, a period before the company existed)
    method: Literal["page_image", "register", "filing_text", "by_definition"]
    by: str
    on: str
    # True once a person has opened the cited page / register and agreed.
    human_spot_checked: bool = False

    @model_validator(mode="after")
    def _date(self) -> "Verification":
        if not DATE.match(self.on):
            raise ValueError("on must be YYYY-MM-DD")
        return self


class DatasetCase(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    company_number: str
    company_name: str
    question: str = Field(min_length=5, max_length=500)
    type: QuestionType
    unanswerable_kind: UnanswerableKind | None = None
    # The pipeline's verdict a correct system gives.
    expected_status: AnswerStatus
    # Where a correct system gets it (None for a refusal). Informational for `answered`: the
    # runner scores the status, the strings and the citation, and reports the method separately.
    expected_method: AnswerMethod | None = None
    # The answer in words, for a person reading a failure.
    expected_answer: str = Field(min_length=3)
    # Every string the answer text must contain (compared on letters and digits only, like
    # evals/answers.py). Required for `answered`.
    expected_values: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    verification: Verification
    split: Split
    note: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> "DatasetCase":
        if not COMPANY_NUMBER.match(self.company_number):
            raise ValueError("company_number must be 8 characters, e.g. 00445790 or SC241685")
        unanswerable = self.type == "unanswerable"
        if unanswerable != (self.unanswerable_kind is not None):
            raise ValueError("unanswerable_kind is set exactly when type is unanswerable")
        if unanswerable and self.expected_status not in REFUSAL_STATUSES:
            raise ValueError(f"an unanswerable question ends in one of {sorted(REFUSAL_STATUSES)}")
        if not unanswerable and self.expected_status == "unverified":
            raise ValueError("a labelled answer is never 'unverified'")
        if self.expected_status == "answered":
            if not self.expected_values:
                raise ValueError("an answered case needs expected_values")
            if not self.evidence:
                raise ValueError("an answered case needs evidence")
            if self.expected_method is None:
                raise ValueError("an answered case needs expected_method")
        if self.expected_status in ("refused", "not_answerable") and self.evidence:
            raise ValueError("a refusal has no evidence")
        if self.expected_status == "not_in_filing" and not self.evidence:
            raise ValueError("not_in_filing needs the filing that says so as evidence")
        if self.verification.method == "page_image" and not any(
            e.kind == "filing_page" for e in self.evidence
        ):
            raise ValueError("page_image verification needs a filing_page evidence")
        if self.verification.method == "register" and not any(
            e.kind == "register" for e in self.evidence
        ):
            raise ValueError("register verification needs a register evidence")
        return self

    @property
    def pages(self) -> dict[str, list[int]]:
        """Transaction id -> the PDF pages that hold the answer (what page recall is scored on)."""
        found: dict[str, list[int]] = {}
        for e in self.evidence:
            if e.kind == "filing_page" and e.transaction_id and e.page:
                found.setdefault(e.transaction_id, []).append(e.page)
        return found
