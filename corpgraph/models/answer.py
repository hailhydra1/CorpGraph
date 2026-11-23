"""What the Q&A pipeline returns: an answer, what it rests on, and what it cost (7.1)."""

from typing import Literal

from pydantic import BaseModel, Field

from corpgraph.models.qa import QuestionPlan

# answered       the answer is stated, with at least one citation that checks out.
# not_in_filing  the filing itself says the information is not there (dormant company, no profit
#                and loss account delivered): nothing to find, however hard one looks.
# not_found      the filings that were read do not contain it. This is NOT a claim that it does not
#                exist: a different filing or page might.
# unverified     a model gave an answer but none of its quotes could be found on the pages it read,
#                so it is shown only as a lead, not as an answer.
# not_answerable the planner judged that no filing could hold it (quarterly figures, opinions).
# refused        the question was declined (it asks about a person, or about the future).
AnswerStatus = Literal[
    "answered", "not_in_filing", "not_found", "unverified", "not_answerable", "refused"
]
# Where the answer came from: the structured registers, an accounts file's tags, or page text.
AnswerMethod = Literal["register", "ixbrl", "pdf"]
CitationKind = Literal["register", "ixbrl", "page"]


class Citation(BaseModel):
    """One piece of evidence. A `page` citation opens the filing's PDF at `page` (a position in
    the PDF, which is what the viewer counts, not the number printed on the page)."""

    source_id: str
    kind: CitationKind
    # Readable name of the source, e.g. "Accounts made up to 31 December 2012, page 39".
    label: str
    # The filing (Companies House transaction id) and its document, for `ixbrl` and `page`.
    transaction_id: str | None = None
    document_id: str | None = None
    page: int | None = None
    # Text copied from the source that supports the answer; for a page, checked against it.
    quote: str | None = None
    verified: bool = True


class FilingRead(BaseModel):
    """A filing the pipeline opened, and what it did there."""

    transaction_id: str
    as_at: str
    method: Literal["ixbrl", "pdf"]
    # Pages the answer step was shown (PDF only).
    pages: list[int] = Field(default_factory=list)
    note: str | None = None


class LLMCall(BaseModel):
    step: str
    alias: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float | None = None
    seconds: float


class Answer(BaseModel):
    status: AnswerStatus
    # Fit to show the user as it is. For not_found it says what was read, so it is never a bare
    # "I don't know".
    text: str
    citations: list[Citation] = Field(default_factory=list)
    # One plain line each: the evidence behind a register answer (kept off `text`, which is short).
    facts: list[str] = Field(default_factory=list)
    # Limits the reader must know about (an officer with no exact date, restated accounts, ...).
    caveats: list[str] = Field(default_factory=list)
    method: AnswerMethod | None = None
    plan: QuestionPlan | None = None
    filings_read: list[FilingRead] = Field(default_factory=list)
    llm_calls: list[LLMCall] = Field(default_factory=list)
    # Wall-clock seconds per pipeline step (plan, route, select, figures, triage, extract, answer).
    timings: dict[str, float] = Field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status in ("answered", "not_in_filing")


PipelineStep = Literal["plan", "route", "select", "figures", "triage", "extract", "answer", "done"]


class PipelineEvent(BaseModel):
    """One progress event: the pipeline reports each step as it starts or finishes (7.2 streams
    these to the browser)."""

    step: PipelineStep
    message: str
    # Small machine-readable detail, e.g. the pages chosen or the filings selected.
    data: dict = Field(default_factory=dict)
