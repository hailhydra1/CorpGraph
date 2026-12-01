"""What the 8.2 runner records for one question, and what it scores (component metrics).

`Observed` is the pipeline's own trail (what it planned, which route, which filings, which pages,
what text came out of them, the answer). `CaseScore` is that trail compared with the dataset label.
Both are plain data, so a result file can be re-scored later without running the pipeline again.
"""

from typing import Literal

from pydantic import BaseModel, Field

from corpgraph.models.answer import Answer
from corpgraph.models.triage import StrategyRun

# Where a wrong answer first went wrong, earliest stage first (the order the pipeline runs in).
FailureStage = Literal[
    "error",  # the pipeline raised (models down, Companies House down): no answer at all
    "planner",
    "route",
    "selection",
    "page_selection",
    "extraction",
    "answer",
    "citation",
]

# The stages in order, for reports.
STAGES: tuple[FailureStage, ...] = (
    "error",
    "planner",
    "route",
    "selection",
    "page_selection",
    "extraction",
    "answer",
    "citation",
)


class ExtractedText(BaseModel):
    """What the extractor returned for one page of one filing."""

    transaction_id: str
    page: int
    text: str


class TriageTrail(BaseModel):
    """One filing's page triage, as the pipeline ran it."""

    transaction_id: str
    strategy: str | None = None
    # Pages handed to extraction, and the ranked candidates before neighbours were added.
    pages: list[int] = Field(default_factory=list)
    ranked: list[int] = Field(default_factory=list)
    pages_ocrd: int = 0
    headers_read: int = 0
    seconds: float = 0.0
    # What each strategy did: its notes, candidates and the pages it OCR'd. Empty in runs saved
    # before 8.3.
    runs: list[StrategyRun] = Field(default_factory=list)


class Observed(BaseModel):
    """Everything the pipeline did for one question."""

    answer: Answer | None = None
    error: str | None = None
    # The route taken (psc_register, ownership_chain, officers, company_profile, filings, refused);
    # None when the plan said "not answerable" and routing never ran.
    route: str | None = None
    # Filings chosen by selection, best first.
    selected: list[str] = Field(default_factory=list)
    triage: list[TriageTrail] = Field(default_factory=list)
    extracted: list[ExtractedText] = Field(default_factory=list)
    # Wall-clock seconds of the whole question, retries for busy models included.
    seconds: float = 0.0
    # How many times every model was busy and the question had to be asked again.
    model_retries: int = 0


class JudgeVerdict(BaseModel):
    correct: bool
    reason: str = ""
    model: str = ""


class Check(BaseModel):
    """One metric on one case. `applies` False means the metric does not apply to this case
    (it stays out of that metric's denominator); otherwise `ok` is the result."""

    applies: bool = True
    ok: bool | None = None
    detail: str = ""


def not_applicable(detail: str = "") -> Check:
    return Check(applies=False, ok=None, detail=detail)


class CaseScore(BaseModel):
    planner_intent: Check
    planner_answerable: Check
    planner_period: Check
    route: Check
    selection: Check  # a gold filing is among the filings chosen
    selection_top1: Check  # ... and it is the first choice
    page_recall: Check  # a gold page is among the pages sent to extraction
    page_ranked_first: Check  # ... and the top-ranked page is a gold page
    extraction: Check  # the expected values are in the text extracted from the gold page
    status: Check  # the pipeline's verdict equals the labelled one
    values: Check  # every expected string is in the answer text
    correct: Check  # end to end: status right and (strings present or the judge agrees)
    citation: Check  # a verified citation of the right filing (and page) or register
    refusal: Check  # an unanswerable question ended in the labelled refusal
    false_refusal: Check  # an answerable question was NOT refused (ok True = not refused)
    failure_stage: FailureStage | None = None
    judge: JudgeVerdict | None = None


class CaseResult(BaseModel):
    id: str
    split: str
    type: str
    company_number: str
    question: str
    expected_status: str
    expected_method: str | None = None
    expected_answer: str = ""
    observed: Observed
    score: CaseScore
