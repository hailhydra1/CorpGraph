import re

from corpgraph.ch import CompaniesHouseClient, NotFoundError
from corpgraph.models import CompanyRef, LookupResult

UK_COUNTRIES = {
    "uk",
    "gb",
    "gbr",
    "united kingdom",
    "great britain",
    "britain",
    "england",
    "scotland",
    "wales",
    "northern ireland",
}

# 8 characters: either all digits, or a 2-letter prefix (SC, NI, OC, LP...) followed by 6 digits.
COMPANY_NUMBER_RE = re.compile(r"^(?:\d{8}|[A-Z]{2}\d{6})$")

SEARCH_TTL = 3600.0
MAX_CANDIDATES = 10


def normalise_company_number(raw: str) -> str | None:
    """Tidy user input into a Companies House number, or None if it cannot be one.

    Purely numeric numbers lose their leading zeros when typed or copied from a spreadsheet, so
    they are padded back to 8 digits.
    """
    number = re.sub(r"\s+", "", raw).upper()
    if number.isdigit() and len(number) <= 8:
        number = number.zfill(8)
    return number if COMPANY_NUMBER_RE.match(number) else None


def _address(parts: dict[str, str] | None) -> str | None:
    if not parts:
        return None
    keys = ("premises", "address_line_1", "address_line_2", "locality", "region", "postal_code")
    joined = ", ".join(parts[k] for k in keys if parts.get(k))
    return joined or None


def _from_profile(profile: dict) -> CompanyRef:
    return CompanyRef(
        company_number=profile["company_number"],
        name=profile["company_name"],
        status=profile.get("company_status"),
        company_type=profile.get("type"),
        date_of_creation=profile.get("date_of_creation"),
        address=_address(profile.get("registered_office_address")),
    )


def _from_search_item(item: dict) -> CompanyRef:
    # CH puts the matched text in `snippet` only when it differs from the current name.
    return CompanyRef(
        company_number=item["company_number"],
        name=item["title"],
        status=item.get("company_status"),
        company_type=item.get("company_type"),
        date_of_creation=item.get("date_of_creation"),
        address=item.get("address_snippet"),
        matched_on=item.get("snippet") or None,
    )


async def lookup_company(
    client: CompaniesHouseClient,
    name: str | None = None,
    company_number: str | None = None,
    country: str | None = None,
) -> LookupResult:
    """Find a UK company by number (exact) or by name (ranked candidates).

    A name search never auto-selects: even a single hit comes back as a candidate, so the caller
    must confirm it. If both a number and a name are given, the number wins and the name is
    ignored, with no fallback to a name search if the number is not found.
    """
    if country and country.strip().lower() not in UK_COUNTRIES:
        return LookupResult(
            status="unsupported_country",
            message=f"Country '{country}' is not supported yet; only UK companies are.",
        )

    if company_number and company_number.strip():
        number = normalise_company_number(company_number)
        if number is None:
            return LookupResult(
                status="invalid_input",
                message=f"'{company_number}' is not a valid company number "
                "(expected 8 digits, or 2 letters then 6 digits, e.g. SC123456).",
            )
        try:
            profile = await client.get_json(f"/company/{number}")
        except NotFoundError:
            return LookupResult(status="not_found", message=f"No company with number {number}.")
        return LookupResult(status="found", company=_from_profile(profile))

    query = (name or "").strip()
    if not query:
        return LookupResult(
            status="invalid_input", message="Give a company name or a company number."
        )

    response = await client.get_json(
        "/search/companies", {"q": query, "items_per_page": MAX_CANDIDATES}, ttl=SEARCH_TTL
    )
    # Keep Companies House's own relevance order.
    candidates = [_from_search_item(item) for item in response.get("items", [])]
    if not candidates:
        return LookupResult(status="not_found", message=f"No companies match '{query}'.")
    return LookupResult(
        status="candidates",
        candidates=candidates,
        total_candidates=response.get("total_results", len(candidates)),
        message="Pick the right company and look it up again by company number.",
    )
