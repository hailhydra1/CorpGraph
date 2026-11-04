import json
from pathlib import Path

import httpx
import pytest

from corpgraph.ch import CompaniesHouseClient, NotFoundError
from corpgraph.models import PscKind
from corpgraph.ownership import fetch_pscs

FIXTURES = Path(__file__).parent / "fixtures" / "ch"

CORPORATE_UK = "00519500"  # Tesco Stores Limited, owned by Tesco Holdings Limited
CORPORATE_NON_UK = "03977902"  # Google UK Limited, owned by a Delaware company
LEGAL_PERSON = "06791686"  # HS2 Ltd, controlled by the Secretary of State for Transport
TWO_PARENTS = "01900907"  # London Underground: a company and a statutory corporation
INDIVIDUALS = "04095977"  # one active and one ceased individual (pseudonymised)
EMPTY_REGISTER = "00445790"  # Tesco PLC: listed, nothing on the register at all
STATEMENT_ONLY = "13391258"  # dissolved company with a "no registrable PSC" statement
CEASED_STATEMENTS = "01624297"  # Microsoft Limited: two ceased statements and a corporate PSC


def make_client(handler) -> CompaniesHouseClient:
    return CompaniesHouseClient(
        "test-key", "https://ch.test", transport=httpx.MockTransport(handler)
    )


class FixtureCH:
    """Serves recorded responses by URL; anything with no recording is a 404."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, str]]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append((request.url.path, dict(request.url.params)))
        name = request.url.path.strip("/").replace("/", "_")
        if "items_per_page" in request.url.params:
            name += f"_items_per_page_{request.url.params['items_per_page']}"
            name += f"_start_index_{request.url.params['start_index']}"
        path = FIXTURES / f"{name}.json"
        if not path.exists():
            return httpx.Response(404)
        return httpx.Response(200, json=json.loads(path.read_text(encoding="utf-8")))


async def register_of(number: str):
    async with make_client(FixtureCH()) as client:
        return await fetch_pscs(client, number)


def register_from(pscs: list[dict], statements: list[dict] | None = None):
    """Build a register from inline payloads (for kinds no real company could be found for)."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/persons-with-significant-control"):
            return httpx.Response(
                200,
                json={
                    "items": pscs,
                    "total_results": len(pscs),
                    "active_count": len(pscs),
                    "ceased_count": 0,
                },
            )
        if statements is None:
            return httpx.Response(404)
        return httpx.Response(200, json={"items": statements, "total_results": len(statements)})

    async def run():
        async with make_client(handler) as client:
            return await fetch_pscs(client, "12345678")

    return run()


# --- each PSC kind ----------------------------------------------------------------------------


async def test_individual_pscs_active_and_ceased_with_natures_and_dates():
    reg = await register_of(INDIVIDUALS)

    assert (reg.pscs_active_count, reg.pscs_ceased_count) == (1, 1)
    assert {p.kind for p in reg.pscs} == {PscKind.INDIVIDUAL}
    [active] = reg.active_pscs
    [ceased] = reg.ceased_pscs
    assert active.notified_on == "2025-02-20"
    assert active.ceased_on is None
    assert active.natures_of_control == ["ownership-of-shares-75-to-100-percent"]
    assert active.nationality == "British"
    assert active.country_of_residence == "England"
    assert active.identification is None
    assert (ceased.notified_on, ceased.ceased_on) == ("2016-04-30", "2025-02-20")
    assert ceased.ceased is True
    assert ceased.natures_of_control == ["ownership-of-shares-50-to-75-percent"]


async def test_individual_records_carry_no_birth_date_address_or_cross_company_link():
    reg = await register_of(INDIVIDUALS)

    assert set(reg.pscs[0].model_dump()) == {
        "kind",
        "source_kind",
        "beneficial_owner",
        "name",
        "notified_on",
        "ceased_on",
        "ceased",
        "natures_of_control",
        "nationality",
        "country_of_residence",
        "identification",
    }


async def test_uk_corporate_entity_psc_has_a_companies_house_registration_number():
    reg = await register_of(CORPORATE_UK)

    [psc] = reg.pscs
    assert psc.kind is PscKind.CORPORATE_ENTITY
    assert psc.source_kind == "corporate-entity-person-with-significant-control"
    assert psc.name == "Tesco Holdings Limited"
    assert psc.beneficial_owner is False
    assert psc.natures_of_control == [
        "ownership-of-shares-75-to-100-percent",
        "voting-rights-75-to-100-percent",
        "right-to-appoint-and-remove-directors",
    ]
    ident = psc.identification
    assert ident.registration_number == "00243011"
    assert ident.place_registered == "Companies House"
    assert ident.country_registered == "England"


async def test_non_uk_corporate_entity_psc_keeps_its_foreign_registration_details():
    reg = await register_of(CORPORATE_NON_UK)

    [psc] = reg.pscs
    assert psc.kind is PscKind.CORPORATE_ENTITY
    assert psc.name == "Alphabet, Inc."
    ident = psc.identification
    assert ident.place_registered == "Delaware"
    assert ident.legal_authority == "Delaware Secretary Of State"
    assert ident.registration_number == "5786925"


async def test_legal_person_psc_is_recognised_from_the_live_kind_string():
    reg = await register_of(LEGAL_PERSON)

    [psc] = reg.pscs
    # The docs say "legal-person-with-significant-control"; the live API says "…-person-with-…".
    assert psc.source_kind == "legal-person-person-with-significant-control"
    assert psc.kind is PscKind.LEGAL_PERSON
    assert psc.name == "The Secretary Of State For Transport"
    assert psc.natures_of_control == ["significant-influence-or-control"]
    assert psc.identification.legal_form == "Ministerial Role"
    assert psc.identification.registration_number is None


async def test_legal_person_kind_string_from_the_docs_is_recognised_too():
    reg = await register_from(
        [{"kind": "legal-person-with-significant-control", "name": "SOME BODY"}]
    )

    assert reg.pscs[0].kind is PscKind.LEGAL_PERSON


async def test_company_with_a_corporate_and_a_legal_person_psc_keeps_both():
    reg = await register_of(TWO_PARENTS)

    assert [(p.name, p.kind) for p in reg.pscs] == [
        ("Transport Trading Limited", PscKind.CORPORATE_ENTITY),
        ("Transport For London", PscKind.LEGAL_PERSON),
    ]
    assert len(reg.active_pscs) == 2


async def test_super_secure_psc_is_kept_with_no_name():
    # Built from the docs' super-secure schema: no name, address, nationality or birth date.
    reg = await register_from(
        [
            {
                "kind": "super-secure-person-with-significant-control",
                "ceased": False,
                "description": "super-secure-persons-with-significant-control",
                "links": {
                    "self": "/company/12345678/persons-with-significant-control/super-secure/x"
                },
            }
        ]
    )

    [psc] = reg.pscs
    assert psc.kind is PscKind.SUPER_SECURE
    assert psc.name is None
    assert psc.natures_of_control == []
    assert psc.active


async def test_beneficial_owner_kinds_map_to_their_base_kind_with_a_flag():
    kinds = [
        "individual-beneficial-owner",
        "corporate-entity-beneficial-owner",
        "legal-person-beneficial-owner",
        "super-secure-beneficial-owner",
    ]
    reg = await register_from([{"kind": k, "name": "X", "natures_of_control": []} for k in kinds])

    assert [p.kind for p in reg.pscs] == [
        PscKind.INDIVIDUAL,
        PscKind.CORPORATE_ENTITY,
        PscKind.LEGAL_PERSON,
        PscKind.SUPER_SECURE,
    ]
    assert all(p.beneficial_owner for p in reg.pscs)


async def test_unknown_kind_is_kept_as_other_with_its_raw_kind():
    reg = await register_from([{"kind": "something-new-with-significant-control", "name": "X"}])

    [psc] = reg.pscs
    assert psc.kind is PscKind.OTHER
    assert psc.source_kind == "something-new-with-significant-control"


async def test_ceased_on_alone_marks_a_psc_ceased():
    reg = await register_from(
        [
            {
                "kind": "individual-person-with-significant-control",
                "name": "X",
                "ceased_on": "2020-01-01",
            }
        ]
    )

    assert reg.pscs[0].ceased is True
    assert reg.active_pscs == []


# --- statements -------------------------------------------------------------------------------


async def test_no_psc_statement_is_surfaced_when_the_psc_list_is_empty():
    reg = await register_of(STATEMENT_ONLY)

    assert reg.pscs == []
    [stmt] = reg.statements
    assert stmt.statement == "no-individual-or-entity-with-signficant-control"
    assert stmt.notified_on == "2021-05-12"
    assert stmt.active
    assert reg.active_statements == [stmt]
    assert stmt.text.startswith(
        "The company knows or has reasonable cause to believe that there is no"
    )


async def test_ceased_statements_are_kept_with_their_dates_next_to_a_psc():
    reg = await register_of(CEASED_STATEMENTS)

    assert len(reg.pscs) == 1
    assert [(s.statement, s.notified_on, s.ceased_on) for s in reg.statements] == [
        ("no-individual-or-entity-with-signficant-control", "2017-06-23", "2017-07-19"),
        ("steps-to-find-psc-not-yet-completed", "2017-06-23", "2016-07-13"),
    ]
    assert reg.active_statements == []


async def test_statement_about_a_named_psc_fills_in_the_name_and_unknown_codes_fall_back():
    reg = await register_from(
        [],
        statements=[
            {
                "statement": "psc-has-failed-to-confirm-changed-details",
                "linked_psc_name": "Acme Holdings Ltd",
                "notified_on": "2020-02-02",
            },
            {"statement": "some-future-statement"},
        ],
    )

    assert reg.statements[0].text.startswith("Acme Holdings Ltd has failed to comply")
    assert reg.statements[1].text == "some-future-statement"


async def test_empty_register_with_no_statements_is_empty_not_an_error():
    reg = await register_of(EMPTY_REGISTER)

    assert reg.pscs == []
    assert reg.statements == []
    assert (reg.pscs_active_count, reg.pscs_ceased_count) == (0, 0)


# --- requests, paging and errors --------------------------------------------------------------


async def test_both_lists_are_requested_without_register_view_so_ceased_entries_are_included():
    ch = FixtureCH()
    async with make_client(ch) as client:
        await fetch_pscs(client, STATEMENT_ONLY)

    paths = sorted(p for p, _ in ch.requests)
    assert paths == [
        f"/company/{STATEMENT_ONLY}/persons-with-significant-control",
        f"/company/{STATEMENT_ONLY}/persons-with-significant-control-statements",
    ]
    assert all("register_view" not in params for _, params in ch.requests)


async def test_pscs_are_fetched_page_by_page_until_total_results():
    total = 250
    starts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/persons-with-significant-control"):
            start = int(request.url.params["start_index"])
            size = int(request.url.params["items_per_page"])
            starts.append(start)
            items = [
                {
                    "kind": "individual-person-with-significant-control",
                    "name": f"PSC {i:03d}",
                    "natures_of_control": ["voting-rights-25-to-50-percent"],
                }
                for i in range(start, min(start + size, total))
            ]
            return httpx.Response(
                200,
                json={
                    "items": items,
                    "total_results": total,
                    "active_count": total,
                    "ceased_count": 0,
                },
            )
        return httpx.Response(404)

    async with make_client(handler) as client:
        reg = await fetch_pscs(client, "12345678")

    assert starts == [0, 100, 200]
    assert [p.name for p in reg.pscs] == [f"PSC {i:03d}" for i in range(total)]


async def test_unknown_company_raises_not_found_instead_of_looking_like_an_empty_register():
    async with make_client(FixtureCH()) as client:
        with pytest.raises(NotFoundError):
            await fetch_pscs(client, "00000001")


async def test_malformed_number_is_rejected_without_calling_the_api():
    ch = FixtureCH()
    async with make_client(ch) as client:
        with pytest.raises(ValueError):
            await fetch_pscs(client, "12-AB")
    assert ch.requests == []


async def test_short_numeric_number_is_padded():
    reg = await register_of("519500")

    assert reg.company_number == CORPORATE_UK
    assert reg.pscs[0].name == "Tesco Holdings Limited"
