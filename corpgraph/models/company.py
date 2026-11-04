from typing import Literal

from pydantic import BaseModel


class CompanyRef(BaseModel):
    """The few fields needed to identify a company, from either a profile or a search hit."""

    company_number: str
    name: str
    status: str | None = None
    company_type: str | None = None
    date_of_creation: str | None = None
    address: str | None = None
    # Set when a name search matched something other than the current name (e.g. a former name).
    matched_on: str | None = None


class LookupResult(BaseModel):
    """Outcome of a company lookup. `status` says which of the other fields is meaningful."""

    status: Literal["found", "candidates", "not_found", "unsupported_country", "invalid_input"]
    company: CompanyRef | None = None
    candidates: list[CompanyRef] = []
    total_candidates: int = 0
    message: str | None = None
