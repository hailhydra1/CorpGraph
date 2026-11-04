import httpx
import pytest
from test_psc import FixtureCH, make_client

from corpgraph.ch import NotFoundError
from corpgraph.models import NodeKind, OwnershipChain, StopReason
from corpgraph.ownership import build_ownership_chain, render_chain

SHARES_75 = "ownership of shares 75 to 100 percent"
FULL_CONTROL = [
    "ownership-of-shares-75-to-100-percent",
    "voting-rights-75-to-100-percent",
    "right-to-appoint-and-remove-directors",
]


async def chain_of(number: str, max_depth: int = 10) -> OwnershipChain:
    async with make_client(FixtureCH()) as client:
        return await build_ownership_chain(client, number, max_depth)


def links(chain: OwnershipChain) -> list[tuple[str, str]]:
    """(owned, owner) pairs by display name, so cases read like the register they came from."""

    def name(node_id: str) -> str:
        return chain.node(node_id).name or "(withheld)"

    return sorted((name(e.owned_id), name(e.owner_id)) for e in chain.edges)


# --- chains checked by hand against the recorded PSC registers ---------------------------------
# Each expected result below was read off the raw PSC JSON of every company on the way up (active
# PSCs only), not copied from the builder's output.


async def test_tesco_stores_climbs_two_uk_companies_to_a_listed_plc_with_no_psc():
    chain = await chain_of("00519500")

    assert links(chain) == [
        ("TESCO HOLDINGS LIMITED", "TESCO PLC"),
        ("TESCO STORES LIMITED", "TESCO HOLDINGS LIMITED"),
    ]
    assert {e.source_company_number for e in chain.edges} == {"00519500", "00243011"}
    assert all(e.natures_of_control == FULL_CONTROL for e in chain.edges)
    [top] = chain.top_nodes
    assert (top.company_number, top.name) == ("00445790", "TESCO PLC")
    assert top.stop_reason is StopReason.NO_ACTIVE_PSC
    # The names shown are the registered ones, not the way the PSC entry spelled them.
    assert [n.name for n in chain.nodes] == [
        "TESCO STORES LIMITED",
        "TESCO HOLDINGS LIMITED",
        "TESCO PLC",
    ]


async def test_london_underground_has_two_owners_and_the_shared_one_is_a_single_node():
    chain = await chain_of("01900907")

    assert links(chain) == [
        ("LONDON UNDERGROUND LIMITED", "TRANSPORT TRADING LIMITED"),
        ("LONDON UNDERGROUND LIMITED", "Transport For London"),
        ("TRANSPORT TRADING LIMITED", "Transport For London"),
    ]
    tfl = [n for n in chain.nodes if n.name == "Transport For London"]
    assert len(tfl) == 1
    assert tfl[0].kind is NodeKind.LEGAL_PERSON
    assert chain.top_nodes == tfl
    # Two routes to the same body is not a cycle.
    assert not any(e.closes_cycle for e in chain.edges)
    direct = next(e for e in chain.edges if e.owned_id == chain.root_id and e.owner_id == tfl[0].id)
    assert direct.natures_of_control == ["significant-influence-or-control"]


async def test_google_uk_stops_at_a_delaware_parent_without_guessing_a_uk_match():
    ch = FixtureCH()
    async with make_client(ch) as client:
        chain = await build_ownership_chain(client, "03977902")

    [top] = chain.top_nodes
    assert top.kind is NodeKind.EXTERNAL
    assert top.name == "Alphabet, Inc."
    assert top.country == "Delaware"
    assert top.registration_number == "5786925"
    assert top.company_number is None
    # "5786925" is a Delaware file number; padded to 05786925 it would be some unrelated UK company.
    assert not any("05786925" in path for path, _ in ch.requests)


async def test_dyson_ends_at_an_individual_and_ignores_the_ceased_one():
    chain = await chain_of("02627406")

    assert links(chain) == [
        ("DYSON LIMITED", "DYSON UK HOLDINGS LIMITED"),
        ("DYSON UK GROUP LIMITED", "Individual PSC (pseudonymised)"),
        ("DYSON UK HOLDINGS LIMITED", "DYSON UK GROUP LIMITED"),
    ]
    [top] = chain.top_nodes
    assert top.kind is NodeKind.INDIVIDUAL
    assert top.id == "individual:07086916:0"  # keyed by the register it came from
    assert chain.owners_of(top.id) == []
    assert chain.owners_of("company:07086916")[0].natures_of_control == FULL_CONTROL


async def test_greene_king_chain_ends_at_a_company_with_a_no_psc_statement():
    chain = await chain_of("00024511")

    assert [n.company_number for n in chain.nodes] == [
        "00024511",
        "12149330",
        "11398252",
        "10003599",
    ]
    [top] = chain.top_nodes
    assert top.stop_reason is StopReason.NO_ACTIVE_PSC
    assert len(top.statements) == 1
    assert top.statements[0].startswith("The company knows or has reasonable cause to believe")


async def test_cornerstone_has_two_parents_that_each_hold_25_to_50_percent():
    chain = await chain_of("08087551", max_depth=2)

    assert links(chain) == [
        (
            "CORNERSTONE TELECOMMUNICATIONS INFRASTRUCTURE LIMITED",
            "Central Tower Holding Company Bv",
        ),
        ("CORNERSTONE TELECOMMUNICATIONS INFRASTRUCTURE LIMITED", "O2 NETWORKS LIMITED"),
        ("O2 NETWORKS LIMITED", "GRANSTONE HOLDCO LIMITED"),
    ]
    top_level = chain.owners_of(chain.root_id)
    assert [e.natures_of_control[:2] for e in top_level] == [
        ["ownership-of-shares-25-to-50-percent", "voting-rights-25-to-50-percent"]
    ] * 2
    dutch = chain.node(top_level[0].owner_id)
    assert dutch.kind is NodeKind.EXTERNAL
    assert dutch.country == "Netherlands"
    # The ceased PSC on this register is not part of the active chain.
    assert len(top_level) == 2


async def test_max_depth_stops_the_climb_and_says_so_without_fetching_that_register():
    ch = FixtureCH()
    async with make_client(ch) as client:
        chain = await build_ownership_chain(client, "08087551", max_depth=2)

    [granstone] = [n for n in chain.nodes if n.company_number == "14907010"]
    assert granstone.stop_reason is StopReason.MAX_DEPTH
    assert not any("14907010/persons" in path for path, _ in ch.requests)
    assert chain.max_depth == 2


# --- synthetic registers for the cases no real company can be relied on to show ----------------


def corporate(number: str, name: str, **ident) -> dict:
    return {
        "kind": "corporate-entity-person-with-significant-control",
        "name": name,
        "natures_of_control": ["ownership-of-shares-75-to-100-percent"],
        "identification": {"registration_number": number, "place_registered": "Companies House"}
        | ident,
    }


def individual(name: str) -> dict:
    return {
        "kind": "individual-person-with-significant-control",
        "name": name,
        "natures_of_control": ["voting-rights-25-to-50-percent"],
    }


class Registry:
    """A tiny fake Companies House: company number -> list of active PSC payloads."""

    def __init__(self, owners: dict[str, list[dict]]) -> None:
        self.owners = owners
        self.paths: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.paths.append(path)
        number = path.split("/")[2]
        if number not in self.owners:
            return httpx.Response(404)
        if path.endswith("/persons-with-significant-control"):
            items = self.owners[number]
            body = {
                "items": items,
                "total_results": len(items),
                "active_count": len(items),
                "ceased_count": 0,
            }
        elif path.endswith("-statements"):
            return httpx.Response(404)
        else:
            body = {
                "company_number": number,
                "company_name": f"CO {number}",
                "company_status": "active",
            }
        return httpx.Response(200, json=body)

    async def chain(self, number: str, max_depth: int = 10) -> OwnershipChain:
        async with make_client(self) as client:
            return await build_ownership_chain(client, number, max_depth)


async def test_a_cycle_is_cut_and_flagged_instead_of_looping():
    reg = Registry(
        {
            "00000001": [corporate("00000002", "B")],
            "00000002": [corporate("00000003", "C")],
            "00000003": [corporate("00000001", "A")],
        }
    )

    chain = await reg.chain("00000001")

    assert [(e.owned_id, e.owner_id, e.closes_cycle) for e in chain.edges] == [
        ("company:00000001", "company:00000002", False),
        ("company:00000002", "company:00000003", False),
        ("company:00000003", "company:00000001", True),
    ]
    assert len(chain.nodes) == 3
    assert "cycle" in render_chain(chain)


async def test_a_company_reached_by_two_routes_is_one_node_and_not_a_cycle():
    reg = Registry(
        {
            "00000001": [corporate("00000002", "B"), corporate("00000003", "C")],
            "00000002": [corporate("00000004", "D")],
            "00000003": [corporate("00000004", "D")],
            "00000004": [individual("Ultimate Owner")],
        }
    )

    chain = await reg.chain("00000001")

    assert len([n for n in chain.nodes if n.company_number == "00000004"]) == 1
    assert len(chain.owners_of("company:00000004")) == 1
    assert len(chain.edges) == 5
    assert not any(e.closes_cycle for e in chain.edges)
    assert reg.paths.count("/company/00000004/persons-with-significant-control") == 1


async def test_a_company_first_met_at_the_depth_limit_is_climbed_if_a_shorter_route_finds_it():
    reg = Registry(
        {
            "00000001": [corporate("00000002", "Y"), corporate("00000003", "X")],
            "00000002": [corporate("00000003", "X")],  # X is two steps up this way, one the other
            "00000003": [corporate("00000004", "Z")],
            "00000004": [],
        }
    )

    chain = await reg.chain("00000001", max_depth=2)

    assert chain.node("company:00000003").stop_reason is None
    assert chain.node("company:00000004").stop_reason is StopReason.MAX_DEPTH


async def test_same_name_on_two_registers_stays_two_individual_nodes():
    reg = Registry(
        {
            "00000001": [corporate("00000002", "B"), individual("Alex Smith")],
            "00000002": [individual("Alex Smith")],
        }
    )

    chain = await reg.chain("00000001")

    people = [n for n in chain.nodes if n.kind is NodeKind.INDIVIDUAL]
    assert sorted(p.id for p in people) == ["individual:00000001:1", "individual:00000002:0"]


async def test_uk_parent_that_companies_house_cannot_find_is_external_with_a_note():
    reg = Registry({"00000001": [corporate("00000009", "Ghost Ltd")]})

    chain = await reg.chain("00000001")

    [top] = chain.top_nodes
    assert top.kind is NodeKind.EXTERNAL
    assert top.registration_number == "00000009"
    assert "no such company was found" in top.note


async def test_uk_parent_with_no_company_number_is_external_with_a_note():
    reg = Registry({"00000001": [corporate("", "Nameless Ltd")]})

    chain = await reg.chain("00000001")

    [top] = chain.top_nodes
    assert top.kind is NodeKind.EXTERNAL
    assert top.note == "Registered in the UK but with no usable company number."


@pytest.mark.parametrize("place", ["Jersey", "Isle Of Man", "Guernsey", "Delaware"])
async def test_crown_dependencies_and_foreign_registries_are_not_treated_as_uk(place):
    reg = Registry({"00000001": [corporate("00000002", "Offshore Ltd", place_registered=place)]})
    reg.owners["00000002"] = [individual("Nobody")]  # would be reached if wrongly treated as UK

    chain = await reg.chain("00000001")

    [top] = chain.top_nodes
    assert top.kind is NodeKind.EXTERNAL
    assert "/company/00000002" not in reg.paths


async def test_unknown_root_raises_not_found_and_bad_number_raises_value_error():
    async with make_client(FixtureCH()) as client:
        with pytest.raises(NotFoundError):
            await build_ownership_chain(client, "00000001")
        with pytest.raises(ValueError):
            await build_ownership_chain(client, "12-AB")


async def test_short_numeric_root_is_padded():
    chain = await chain_of("519500")

    assert chain.root_id == "company:00519500"


# --- rendering ---------------------------------------------------------------------------------


async def test_render_marks_the_repeat_visit_to_a_shared_owner_and_the_end_of_the_chain():
    text = render_chain(await chain_of("01900907"))

    assert text.splitlines()[0] == "LONDON UNDERGROUND LIMITED (01900907) [active]"
    assert text.count("Transport For London (legal person") == 2
    assert text.count("[shown above]") == 1
    assert SHARES_75 in text

    tesco = render_chain(await chain_of("00519500"))
    assert tesco.splitlines()[-1].endswith("[no active PSC]")
