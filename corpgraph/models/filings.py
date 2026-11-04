from typing import Any

from pydantic import BaseModel, computed_field


class FilingAnnotation(BaseModel):
    """A note Companies House attached to a filing, e.g. that part of it was made unavailable."""

    text: str | None = None
    date: str | None = None


class FilingItem(BaseModel):
    transaction_id: str
    # Companies House's own labels. Its docs list only 11 categories; the live API sends more
    # (e.g. "confirmation-statement", "gazette"), so these are plain strings, not an enum.
    category: str | None = None
    subcategory: str | None = None
    # Form type, e.g. "AA" (accounts), "CS01" (confirmation statement).
    type: str
    # Companies House's description code, e.g. "accounts-with-accounts-type-micro-entity", or
    # "legacy" for old filings whose text is in description_values["description"].
    description: str | None = None
    # Undocumented by Companies House; holds the values the description is filled in with.
    description_values: dict[str, Any] = {}
    # When Companies House processed the filing. Not the period it covers: use made_up_date.
    date: str
    # The date the filing is about (accounts period end, change date, ...), where there is one.
    action_date: str | None = None
    # Accounts only: the period end the accounts are made up to. Unset for other filings, even
    # those that carry a made_up_date in description_values (e.g. a change of accounting date).
    made_up_date: str | None = None
    # Accounts only: "micro-entity", "total-exemption-full", "dormant", ... as Companies House
    # spells it (including its own typos). Tells whether a profit and loss account can exist.
    accounts_type: str | None = None
    paper_filed: bool = False
    pages: int | None = None
    # Id in the Document API, which a later feature uses to fetch the filing itself.
    document_id: str | None = None
    annotations: list[FilingAnnotation] = []

    @computed_field
    @property
    def has_document(self) -> bool:
        return self.document_id is not None


class FilingHistory(BaseModel):
    """One page of a company's filing history, newest first, or all of it."""

    company_number: str
    # Filings matching the request (all of them, or those in the requested categories).
    total_count: int
    start_index: int
    items_per_page: int
    items: list[FilingItem] = []

    @property
    def accounts(self) -> list[FilingItem]:
        """The filings that are accounts for a period (not changes of accounting date)."""
        return [i for i in self.items if i.made_up_date is not None]


class DocumentFormat(BaseModel):
    content_type: str
    content_length: int | None = None


class DocumentInfo(BaseModel):
    """What the Document API says about one filing's document, before any of it is downloaded."""

    document_id: str
    company_number: str | None = None
    # Companies House's own label for the document, e.g. "accounts".
    category: str | None = None
    pages: int | None = None
    # The date the document is about; for accounts, the period end.
    significant_date: str | None = None
    created_at: str | None = None
    # Every format Companies House holds for it, e.g. application/pdf, application/xhtml+xml.
    formats: list[DocumentFormat] = []

    def has_format(self, content_type: str) -> bool:
        return any(f.content_type == content_type for f in self.formats)

    @computed_field
    @property
    def has_pdf(self) -> bool:
        return self.has_format("application/pdf")

    @computed_field
    @property
    def has_ixbrl(self) -> bool:
        """True if the accounts exist as machine-readable inline XBRL (served as XHTML)."""
        return self.has_format("application/xhtml+xml")


class FilingDocument(BaseModel):
    """A filing together with what Companies House holds as its document."""

    filing: FilingItem
    document: DocumentInfo
