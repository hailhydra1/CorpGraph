import asyncio

from corpgraph.ch import CompaniesHouseClient
from corpgraph.ch.paging import fetch_all
from corpgraph.lookup import normalise_company_number
from corpgraph.models import (
    Psc,
    PscIdentification,
    PscKind,
    PscRegister,
    PscStatement,
)

# Prefixes of Companies House's `kind` strings. The docs list the legal-person kind as
# "legal-person-with-significant-control" but the live API sends
# "legal-person-person-with-significant-control", so match on the prefix.
_KIND_PREFIXES = (
    ("individual-", PscKind.INDIVIDUAL),
    ("corporate-entity-", PscKind.CORPORATE_ENTITY),
    ("legal-person-", PscKind.LEGAL_PERSON),
    ("super-secure-", PscKind.SUPER_SECURE),
)


async def fetch_pscs(client: CompaniesHouseClient, company_number: str) -> PscRegister:
    """Fetch the full PSC register for one company: PSCs and statements, active and ceased.

    Raises ValueError for a malformed number and NotFoundError if the company does not exist.
    Both lists are requested without `register_view`, which defaults to false and so includes
    every ceased entry rather than only those ceased during an election period.
    """
    number = normalise_company_number(company_number)
    if number is None:
        raise ValueError(f"'{company_number}' is not a valid company number")

    base = f"/company/{number}"
    # A company with no PSCs still answers 200 with an empty list, so a 404 on this one can only
    # mean the company does not exist. Statements 404 whenever there are none.
    (pscs_page, pscs_raw), (_, statements_raw) = await asyncio.gather(
        fetch_all(
            client, f"{base}/persons-with-significant-control", "total_results", missing_ok=False
        ),
        fetch_all(client, f"{base}/persons-with-significant-control-statements", "total_results"),
    )

    return PscRegister(
        company_number=number,
        pscs=[_psc(p) for p in pscs_raw],
        statements=[_statement(s) for s in statements_raw],
        pscs_active_count=pscs_page.get("active_count", 0),
        pscs_ceased_count=pscs_page.get("ceased_count", 0),
    )


def _kind(source_kind: str) -> PscKind:
    for prefix, kind in _KIND_PREFIXES:
        if source_kind.startswith(prefix):
            return kind
    return PscKind.OTHER


def _identification(raw: dict | None) -> PscIdentification | None:
    if not raw:
        return None
    return PscIdentification(
        legal_form=raw.get("legal_form"),
        legal_authority=raw.get("legal_authority"),
        country_registered=raw.get("country_registered"),
        place_registered=raw.get("place_registered"),
        registration_number=raw.get("registration_number"),
    )


def _psc(raw: dict) -> Psc:
    source_kind = raw.get("kind", "")
    ceased_on = raw.get("ceased_on")
    return Psc(
        kind=_kind(source_kind),
        source_kind=source_kind,
        beneficial_owner=source_kind.endswith("beneficial-owner"),
        name=raw.get("name"),
        notified_on=raw.get("notified_on"),
        ceased_on=ceased_on,
        ceased=bool(raw.get("ceased")) or ceased_on is not None,
        natures_of_control=raw.get("natures_of_control", []),
        nationality=raw.get("nationality"),
        country_of_residence=raw.get("country_of_residence"),
        identification=_identification(raw.get("identification")),
    )


def _statement(raw: dict) -> PscStatement:
    return PscStatement(
        statement=raw["statement"],
        notified_on=raw.get("notified_on"),
        ceased_on=raw.get("ceased_on"),
        linked_psc_name=raw.get("linked_psc_name"),
        restrictions_notice_withdrawal_reason=raw.get("restrictions_notice_withdrawal_reason"),
    )
