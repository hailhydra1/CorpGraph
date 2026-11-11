"""What selective extraction returns: the content of the chosen pages, and what it cost."""

from pydantic import BaseModel, Field


class ExtractedTable(BaseModel):
    markdown: str
    # Cell text row by row, header row first when the table has one. Merged cells are repeated.
    rows: list[list[str]] = Field(default_factory=list)


class ExtractedPage(BaseModel):
    """One page of the ORIGINAL PDF as the extractor read it (layout, tables, OCR)."""

    page: int
    # Reading-order text of the page, tables included as markdown tables.
    markdown: str
    tables: list[ExtractedTable] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    document_id: str
    # The requested pages that were read (from the cache or just now), sorted.
    pages: list[ExtractedPage] = Field(default_factory=list)
    requested: list[int] = Field(default_factory=list)
    cached_pages: list[int] = Field(default_factory=list)
    converted_pages: list[int] = Field(default_factory=list)
    # Requested pages the extractor returned nothing for (out of range pages are in `notes`).
    missing_pages: list[int] = Field(default_factory=list)
    extractor: str = ""
    # Wall-clock time of the whole call, and of the extractor alone (the rest is splitting the
    # PDF and the cache).
    seconds: float = 0.0
    convert_seconds: float = 0.0
    notes: list[str] = Field(default_factory=list)

    def page(self, number: int) -> ExtractedPage | None:
        return next((p for p in self.pages if p.page == number), None)
