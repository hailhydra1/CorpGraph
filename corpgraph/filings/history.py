import re
from collections.abc import Sequence
from typing import Any

from corpgraph.ch import CompaniesHouseClient
from corpgraph.ch.paging import PAGE_SIZE, fetch_all, get_or_none
from corpgraph.lookup import normalise_company_number
from corpgraph.models import FilingAnnotation, FilingHistory, FilingItem

# Transaction ids are URL-safe base64; this keeps anything else out of the request path.
_TRANSACTION_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")

# The list changes whenever the company files something, unlike the filings themselves.
LIST_TTL = 3600.0


async def fetch_filing_page(
    client: CompaniesHouseClient,
    company_number: str,
    *,
    categories: Sequence[str] | None = None,
    start_index: int = 0,
    items_per_page: int = 25,
) -> FilingHistory:
    """One page of the filing history, newest first.

    `categories` filters (inclusive); Companies House answers an unknown category with an empty
    list, not an error. Raises ValueError for a malformed number or page size and NotFoundError if
    the company does not exist.
    """
    number = _valid_number(company_number)
    if not 1 <= items_per_page <= PAGE_SIZE:
        # Companies House silently caps the size at 100, which would break paging by offset.
        raise ValueError(f"items_per_page must be between 1 and {PAGE_SIZE}")
    if start_index < 0:
        raise ValueError("start_index must not be negative")

    params: dict[str, Any] = {"items_per_page": items_per_page, "start_index": start_index}
    if categories:
        params["category"] = ",".join(categories)
    page = await _get_page(client, number, params)
    items = page.get("items", [])
    total = page.get("total_count", 0)
    await _check_company_exists(client, number, total)
    return FilingHistory(
        company_number=number,
        total_count=total,
        start_index=start_index,
        items_per_page=items_per_page,
        items=[_item(i) for i in items],
    )


async def fetch_filing_history(
    client: CompaniesHouseClient,
    company_number: str,
    *,
    categories: Sequence[str] | None = None,
) -> FilingHistory:
    """Every filing (or every one in `categories`), newest first, walking all the pages.

    A large company has thousands of filings (Tesco PLC: 8,000+, 80+ requests), so filter by
    category where the whole list is not needed.
    """
    number = _valid_number(company_number)
    params = {"category": ",".join(categories)} if categories else None
    page, items = await fetch_all(
        client,
        f"/company/{number}/filing-history",
        "total_count",
        params=params,
        ttl=LIST_TTL,
    )
    total = page.get("total_count", 0)
    await _check_company_exists(client, number, total)
    return FilingHistory(
        company_number=number,
        total_count=total,
        start_index=0,
        items_per_page=len(items),
        items=[_item(i) for i in items],
    )


async def fetch_filing(
    client: CompaniesHouseClient, company_number: str, transaction_id: str
) -> FilingItem:
    """One filing by its transaction id. A filing is only addressable within its company.

    Raises ValueError for a malformed number or id and NotFoundError if there is no such filing.
    """
    number = _valid_number(company_number)
    if not _TRANSACTION_ID.fullmatch(transaction_id):
        raise ValueError(f"'{transaction_id}' is not a valid transaction id")
    raw = await client.get_json(f"/company/{number}/filing-history/{transaction_id}")
    return _item(raw)


def _valid_number(company_number: str) -> str:
    number = normalise_company_number(company_number)
    if number is None:
        raise ValueError(f"'{company_number}' is not a valid company number")
    return number


async def _get_page(client: CompaniesHouseClient, number: str, params: dict[str, Any]) -> dict:
    path = f"/company/{number}/filing-history"
    return await get_or_none(client, path, params, ttl=LIST_TTL) or {}


async def _check_company_exists(client: CompaniesHouseClient, number: str, total: int) -> None:
    """Companies House answers 200 with no filings for a company that does not exist, so an
    empty result is checked against the profile (which raises NotFoundError)."""
    if total == 0:
        await client.get_json(f"/company/{number}")


def _item(raw: dict) -> FilingItem:
    category = raw.get("category")
    description = raw.get("description")
    values = raw.get("description_values") or {}
    made_up_date = accounts_type = None
    # Only real accounts: a change of accounting reference date (AA01) and an annual return also
    # carry a made_up_date in their values, but it is not a period these filings account for.
    if category == "accounts" and (description or "").startswith("accounts-"):
        made_up_date = values.get("made_up_date")
        accounts_type = (description or "").partition("accounts-type-")[2] or None
    return FilingItem(
        transaction_id=raw["transaction_id"],
        category=category,
        subcategory=raw.get("subcategory"),
        type=raw.get("type", ""),
        description=description,
        description_values=values,
        date=raw["date"],
        action_date=raw.get("action_date"),
        made_up_date=made_up_date,
        accounts_type=accounts_type,
        paper_filed=bool(raw.get("paper_filed")),
        pages=raw.get("pages"),
        document_id=_document_id((raw.get("links") or {}).get("document_metadata")),
        annotations=[
            FilingAnnotation(text=a.get("annotation"), date=a.get("date"))
            for a in raw.get("annotations", [])
        ],
    )


def _document_id(metadata_url: str | None) -> str | None:
    """The id from a Document API link like https://document-api.../document/<id>."""
    if not metadata_url:
        return None
    return metadata_url.rstrip("/").rsplit("/", 1)[-1] or None
