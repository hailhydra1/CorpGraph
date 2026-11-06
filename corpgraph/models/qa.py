"""What the question planner returns: a structured reading of a natural-language question."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from corpgraph.models.filings import FilingItem

Intent = Literal["ownership", "financial_figure", "officers", "status_event", "address", "other"]

# Figures read from the accounts. "other" is any other figure (dividends, share capital, ...).
Metric = Literal[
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
]

OwnershipFocus = Literal["ultimate_parent", "immediate_parent", "any_owner"]

PeriodKind = Literal["none", "current", "year", "range", "date"]

MIN_YEAR, MAX_YEAR = 1800, 2200


class Period(BaseModel):
    """When the question is about. `year` and `end_year` are calendar years; for accounts they
    mean the financial year, matched on the accounts' made-up date, not the filing date."""

    kind: PeriodKind
    year: int | None = Field(description="kind year, or the first year of a range")
    end_year: int | None = Field(description="kind range only")
    as_of: date | None = Field(description="kind date only, YYYY-MM-DD")

    @model_validator(mode="after")
    def _consistent(self) -> "Period":
        # A field the kind needs but lacks is a wrong answer (the next model gets a go); a field
        # the kind does not use carries no meaning, so it is cleared rather than argued over.
        needs = {"year": ["year"], "range": ["year", "end_year"], "date": ["as_of"]}
        for name in needs.get(self.kind, []):
            if getattr(self, name) is None:
                raise ValueError(f"period kind '{self.kind}' needs '{name}'")
        if self.kind not in ("year", "range"):
            self.year = None
        if self.kind != "range":
            self.end_year = None
        if self.kind != "date":
            self.as_of = None
        for value in (self.year, self.end_year):
            if value is not None and not MIN_YEAR <= value <= MAX_YEAR:
                raise ValueError(f"year {value} is not a plausible year")
        if self.kind == "range" and self.end_year < self.year:  # type: ignore[operator]
            raise ValueError("range ends before it starts")
        return self


class QuestionPlan(BaseModel):
    # The definitions of each value are in the planner's prompt, which the model reads in full.
    intent: Intent
    period: Period
    metric: Metric | None = Field(description="financial_figure only, otherwise null")
    ownership_focus: OwnershipFocus | None = Field(description="ownership only, otherwise null")
    answerable_in_principle: bool
    unanswerable_reason: str | None = Field(description="one sentence, only when not answerable")

    @model_validator(mode="after")
    def _consistent(self) -> "QuestionPlan":
        if self.intent == "financial_figure":
            self.metric = self.metric or "other"
        else:
            self.metric = None
        if self.intent == "ownership":
            self.ownership_focus = self.ownership_focus or "any_owner"
        else:
            self.ownership_focus = None
        if self.answerable_in_principle:
            self.unanswerable_reason = None
        elif not (self.unanswerable_reason or "").strip():
            self.unanswerable_reason = "This cannot be answered from Companies House data."
        return self

    def comparable(self) -> dict:
        """Everything except the free-text reason: what 'the same plan' means in tests and evals."""
        return self.model_dump(mode="json", exclude={"unanswerable_reason"})


# Where an answer comes from. Everything except "filings" and "refused" is structured Companies
# House data, with no document fetched.
Route = Literal[
    "psc_register", "ownership_chain", "officers", "company_profile", "filings", "refused"
]


class RouteResult(BaseModel):
    """What the router decided for one planned question.

    `filings` means the structured data cannot answer it and the filing path (5.4 onwards) must;
    `refused` means no source could, and `reason` says why in words fit for the user.
    """

    route: Route
    # A short, deterministic statement of the answer; None for `filings` and `refused`.
    answer: str | None = None
    # The evidence behind it, one plain-text line each, for the answer step (7.1) to cite.
    facts: list[str] = []
    # Limits the reader must know about, e.g. officers with no exact appointment date.
    caveats: list[str] = []
    # Why the question was refused, or why it falls through to the filings.
    reason: str | None = None

    @property
    def answered(self) -> bool:
        return self.route not in ("filings", "refused")


class SelectedFiling(BaseModel):
    """One filing chosen to answer a question, with why."""

    rank: int
    filing: FilingItem
    # The date the filing speaks about: accounts' made-up date, an annual return's or confirmation
    # statement's review date, otherwise the date of the event filed.
    as_at: date
    reason: str
    # From the Document API; None when it could not be asked or has no answer.
    has_pdf: bool | None = None
    has_ixbrl: bool | None = None


class FilingSelection(BaseModel):
    """The filings worth reading for one planned question, best first."""

    company_number: str
    # Companies House filing categories searched, in order of preference.
    categories: list[str] = []
    selected: list[SelectedFiling] = []
    # Things the reader must know: nothing suitable, accounts that cannot hold the figure, ...
    notes: list[str] = []
    # True when the language model broke a tie the rules could not.
    used_llm: bool = False
