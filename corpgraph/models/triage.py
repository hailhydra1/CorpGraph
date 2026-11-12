"""What page triage returns: ranked candidate pages, and how the chain got to them."""

from typing import Literal

from pydantic import BaseModel, Field

StrategyName = Literal["outline", "text_layer", "fast_ocr"]


class PageCandidate(BaseModel):
    """One page that may hold the answer. Higher score is better, within one strategy only:
    scores of different strategies are not comparable."""

    page: int
    score: float
    reason: str


class StrategyRun(BaseModel):
    """What one strategy found when the chain ran it."""

    strategy: StrategyName
    candidates: list[PageCandidate] = Field(default_factory=list)
    # True when the strategy found pages it stands behind (the chain stops there). An empty
    # result, or a weak one (no strong keyword, or printed page numbers it could not match to
    # PDF pages), is not confident and the chain moves on.
    confident: bool = False
    # Outline only: every page of the sections that matched. Larger than a few pages means "the
    # answer is somewhere in here", and the strategies after it search only these pages.
    section_pages: list[int] = Field(default_factory=list)
    # The pages this run was limited to, None for the whole document.
    scope: list[int] | None = None
    # Pages read by OCR during this run (a page already read earlier is not read twice).
    pages_ocrd: list[int] = Field(default_factory=list)
    # Title strips (the top of a page) read by OCR during this run; cheaper than a whole page.
    headers_read: int = 0
    seconds: float = 0.0
    notes: list[str] = Field(default_factory=list)


class TriageOutcome(BaseModel):
    """The pages to extract for one question, and the evidence trail."""

    # The strategy whose candidates were used; None when nothing was found at all.
    chosen_by: StrategyName | None = None
    candidates: list[PageCandidate] = Field(default_factory=list)
    # The pages to hand to extraction: the top candidates plus their neighbours, sorted.
    pages: list[int] = Field(default_factory=list)
    runs: list[StrategyRun] = Field(default_factory=list)
    ocr_pages: list[int] = Field(default_factory=list)
    # Pages whose title strip was read (not the whole page).
    header_pages: list[int] = Field(default_factory=list)
    ocr_seconds: float = 0.0
    seconds: float = 0.0
    notes: list[str] = Field(default_factory=list)

    @property
    def found(self) -> bool:
        return bool(self.pages)
