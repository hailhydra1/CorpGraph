from pydantic import BaseModel, Field


class PageInfo(BaseModel):
    """One page of a PDF. Numbers are 1-based, sizes are PDF points (1/72 inch)."""

    number: int
    width: float
    height: float
    # Non-whitespace characters in the page's text layer. A scanned page has none.
    text_chars: int
    has_text_layer: bool


class OutlineEntry(BaseModel):
    """A bookmark. `page` is None when the bookmark's destination could not be resolved."""

    title: str
    level: int = 0
    page: int | None = None


class ContentsEntry(BaseModel):
    """One line of a printed contents page.

    `printed_page` is the number printed on the contents page, which is the page number the
    accounts print on their own pages, NOT the position in the PDF: a cover or an auditor's
    page can shift the two. Mapping one to the other is left to the triage step.
    """

    title: str
    printed_page: int
    printed_end_page: int | None = None


class ContentsPage(BaseModel):
    page: int
    entries: list[ContentsEntry]


class PageInventory(BaseModel):
    page_count: int
    pages: list[PageInfo]
    outline: list[OutlineEntry] = Field(default_factory=list)
    contents_page: ContentsPage | None = None
    # Why something is missing, e.g. the first pages are scans so no contents page can be read.
    notes: list[str] = Field(default_factory=list)

    @property
    def text_pages(self) -> list[int]:
        return [p.number for p in self.pages if p.has_text_layer]

    @property
    def image_only_pages(self) -> list[int]:
        """Pages with no usable text layer: the ones that need OCR to be read."""
        return [p.number for p in self.pages if not p.has_text_layer]

    @property
    def is_scanned(self) -> bool:
        """True when no page has a text layer at all (a paper filing that was scanned)."""
        return self.page_count > 0 and not self.text_pages
