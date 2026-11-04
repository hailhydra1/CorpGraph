import asyncio
from typing import Any

from corpgraph.ch import CompaniesHouseClient, NotFoundError
from corpgraph.lookup import normalise_company_number
from corpgraph.models import (
    AccountsInfo,
    Address,
    Charge,
    CompanySnapshot,
    ConfirmationStatementInfo,
    InsolvencyCase,
    InsolvencyDate,
    InsolvencyPractitioner,
    Officer,
    PreviousName,
    Profile,
)

PAGE_SIZE = 100


async def build_snapshot(client: CompaniesHouseClient, company_number: str) -> CompanySnapshot:
    """Assemble profile, officers, charges and insolvency for one company.

    Raises ValueError for a malformed number and NotFoundError if the company does not exist.
    Officers, charges and insolvency are always requested rather than guessed from the profile:
    its `has_charges` flag is deprecated and was seen to be false for a company with charges.
    """
    number = normalise_company_number(company_number)
    if number is None:
        raise ValueError(f"'{company_number}' is not a valid company number")

    profile_raw = await client.get_json(f"/company/{number}")
    (
        (officers_page, officers_raw),
        (_, charges_raw),
        insolvency_raw,
    ) = await asyncio.gather(
        _fetch_all(client, f"/company/{number}/officers", "total_results"),
        _fetch_all(client, f"/company/{number}/charges", "total_count"),
        _get_or_none(client, f"/company/{number}/insolvency"),
    )
    insolvency_raw = insolvency_raw or {}

    return CompanySnapshot(
        profile=_profile(profile_raw),
        registered_office=_address(profile_raw.get("registered_office_address")),
        previous_names=[_previous_name(n) for n in profile_raw.get("previous_company_names", [])],
        officers=sorted(
            (_officer(o) for o in officers_raw),
            key=lambda o: (o.appointed_on or o.appointed_before or "9999", o.name),
        ),
        officers_active_count=officers_page.get("active_count", 0),
        officers_resigned_count=officers_page.get("resigned_count", 0),
        charges=[_charge(c) for c in charges_raw],
        insolvency_status=insolvency_raw.get("status", []),
        insolvency_cases=[_insolvency_case(c) for c in insolvency_raw.get("cases", [])],
    )


async def _get_or_none(
    client: CompaniesHouseClient, path: str, params: dict[str, Any] | None = None
) -> Any | None:
    """Sub-resources answer 404 when there is nothing to list; treat that as empty."""
    try:
        return await client.get_json(path, params)
    except NotFoundError:
        return None


async def _fetch_all(
    client: CompaniesHouseClient, path: str, total_key: str
) -> tuple[dict, list[dict]]:
    """Walk a paged list. Returns the first page (for its counts) and every item."""
    first: dict = {}
    items: list[dict] = []
    while True:
        page = await _get_or_none(
            client, path, {"items_per_page": PAGE_SIZE, "start_index": len(items)}
        )
        if page is None:
            break
        first = first or page
        batch = page.get("items", [])
        items.extend(batch)
        if not batch or len(items) >= page.get(total_key, 0):
            break
    return first, items


def _profile(raw: dict) -> Profile:
    accounts = raw.get("accounts") or {}
    next_accounts = accounts.get("next_accounts") or {}
    last_accounts = accounts.get("last_accounts") or {}
    confirmation = raw.get("confirmation_statement") or {}
    # The flat accounts.next_due / next_made_up_to / overdue are deprecated but still returned;
    # use the nested values and fall back to them for older-shaped responses.
    return Profile(
        company_number=raw["company_number"],
        name=raw["company_name"],
        status=raw.get("company_status"),
        status_detail=raw.get("company_status_detail"),
        company_type=raw.get("type"),
        subtype=raw.get("subtype"),
        jurisdiction=raw.get("jurisdiction"),
        date_of_creation=raw.get("date_of_creation"),
        date_of_cessation=raw.get("date_of_cessation"),
        sic_codes=raw.get("sic_codes", []),
        accounts=AccountsInfo(
            next_due=next_accounts.get("due_on") or accounts.get("next_due"),
            next_period_end=next_accounts.get("period_end_on") or accounts.get("next_made_up_to"),
            overdue=next_accounts.get("overdue", accounts.get("overdue")),
            last_period_end=last_accounts.get("period_end_on") or last_accounts.get("made_up_to"),
            last_type=last_accounts.get("type"),
        )
        if accounts
        else None,
        confirmation_statement=ConfirmationStatementInfo(
            last_made_up_to=confirmation.get("last_made_up_to"),
            next_due=confirmation.get("next_due"),
            next_made_up_to=confirmation.get("next_made_up_to"),
            overdue=confirmation.get("overdue"),
        )
        if confirmation
        else None,
    )


def _address(raw: dict | None) -> Address | None:
    return Address(**raw) if raw else None


def _previous_name(raw: dict) -> PreviousName:
    return PreviousName(
        name=raw["name"], effective_from=raw.get("effective_from"), ceased_on=raw.get("ceased_on")
    )


def _officer(raw: dict) -> Officer:
    return Officer(
        name=raw["name"],
        role=raw.get("officer_role"),
        appointed_on=raw.get("appointed_on"),
        appointed_before=raw.get("appointed_before"),
        resigned_on=raw.get("resigned_on"),
        nationality=raw.get("nationality"),
        country_of_residence=raw.get("country_of_residence"),
        occupation=raw.get("occupation"),
    )


def _description(raw: dict | list | None) -> str | None:
    # The docs show these as arrays, but the live API returns a single object.
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    return (raw or {}).get("description")


def _charge(raw: dict) -> Charge:
    return Charge(
        charge_number=raw.get("charge_number"),
        charge_code=raw.get("charge_code"),
        status=raw.get("status"),
        created_on=raw.get("created_on"),
        delivered_on=raw.get("delivered_on"),
        satisfied_on=raw.get("satisfied_on"),
        classification=_description(raw.get("classification")),
        persons_entitled=[p["name"] for p in raw.get("persons_entitled", []) if p.get("name")],
        particulars=_description(raw.get("particulars")),
    )


def _insolvency_case(raw: dict) -> InsolvencyCase:
    return InsolvencyCase(
        type=raw.get("type"),
        number=raw.get("number"),
        dates=[InsolvencyDate(type=d["type"], date=d.get("date")) for d in raw.get("dates", [])],
        practitioners=[
            InsolvencyPractitioner(
                name=p["name"],
                role=p.get("role"),
                appointed_on=p.get("appointed_on"),
                ceased_to_act_on=p.get("ceased_to_act_on"),
            )
            for p in raw.get("practitioners", [])
        ],
        notes=raw.get("notes", []),
    )
