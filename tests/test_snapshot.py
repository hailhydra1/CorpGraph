import json
from pathlib import Path

import httpx
import pytest

from corpgraph.ch import CompaniesHouseClient, NotFoundError
from corpgraph.snapshot import build_snapshot, render_snapshot

FIXTURES = Path(__file__).parent / "fixtures" / "ch"

PLC = "00445790"  # Tesco PLC: active PLC, 9 charges, 74 officers
DISSOLVED = "13391258"
SMALL_PRIVATE = "04095977"
LIQUIDATION = "SC241685"
PLC_NO_CHARGES = "07524813"  # Rolls-Royce Holdings plc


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


async def snapshot_of(number: str):
    async with make_client(FixtureCH()) as client:
        return await build_snapshot(client, number)


# --- five recorded companies --------------------------------------------------------------


async def test_plc_snapshot():
    snap = await snapshot_of(PLC)

    p = snap.profile
    assert (p.name, p.status, p.company_type, p.jurisdiction) == (
        "TESCO PLC",
        "active",
        "plc",
        "england-wales",
    )
    assert p.date_of_creation == "1947-11-27"
    assert p.sic_codes == ["47110"]
    assert p.accounts.next_due == "2027-08-26"
    assert p.accounts.last_period_end == "2026-02-28"
    assert p.accounts.last_type == "group"
    assert p.confirmation_statement.next_due == "2027-07-02"
    assert snap.registered_office.postal_code == "AL7 1GA"
    assert [n.name for n in snap.previous_names] == [
        "TESCO STORES (HOLDINGS) PUBLIC LIMITED COMPANY",
        "TESCO STORES (HOLDINGS) LIMITED",
    ]
    assert snap.previous_names[0].effective_from == "1981-12-14"
    assert snap.previous_names[0].ceased_on == "1983-08-25"


async def test_charges_are_found_even_though_the_profile_says_has_charges_false():
    snap = await snapshot_of(PLC)

    assert len(snap.charges) == 9
    assert [c.status for c in snap.charges].count("outstanding") == 2
    satisfied = next(c for c in snap.charges if c.status == "fully-satisfied")
    assert satisfied.satisfied_on is not None
    first = snap.charges[0]
    assert first.classification == "Account security agreement"
    assert first.persons_entitled and first.particulars


async def test_officers_current_and_resigned_match_companies_house_counts():
    snap = await snapshot_of(PLC)

    assert len(snap.officers) == 74
    assert len(snap.current_officers) == snap.officers_active_count == 11
    assert len(snap.former_officers) == snap.officers_resigned_count == 63
    assert all(o.resigned_on for o in snap.former_officers)
    # Sorted by appointment date, oldest first; pre-1992 appointments (no exact date) sort by
    # their "appointed before" bound.
    dates = [o.appointed_on or o.appointed_before for o in snap.officers]
    assert dates == sorted(dates)


async def test_pre_1992_appointments_keep_their_appointed_before_bound():
    snap = await snapshot_of(PLC)

    old = [o for o in snap.officers if o.appointed_on is None]
    assert len(old) == 13
    assert all(o.appointed_before == "1991-06-07" for o in old)
    assert old == snap.officers[: len(old)]


async def test_dissolved_company_has_no_current_officers_despite_missing_resignation_date():
    snap = await snapshot_of(DISSOLVED)

    assert snap.profile.status == "dissolved"
    assert snap.profile.date_of_cessation == "2026-08-11"
    assert len(snap.officers) == 2
    assert any(o.resigned_on is None for o in snap.officers)
    assert snap.current_officers == []
    assert len(snap.former_officers) == 2
    # A dissolved company has no upcoming deadlines.
    assert snap.profile.accounts.next_due is None
    assert snap.profile.accounts.last_type == "dormant"
    assert snap.charges == []


async def test_small_private_company_with_one_person_in_two_roles():
    snap = await snapshot_of(SMALL_PRIVATE)

    assert snap.profile.company_type == "ltd"
    assert len(snap.officers) == 5
    assert len(snap.current_officers) == 2
    same_person = [o for o in snap.officers if o.name == "SURNAME1, Forename1"]
    assert sorted(o.role for o in same_person) == ["director", "secretary"]
    assert snap.profile.accounts.last_type == "total-exemption-full"
    assert snap.charges == []
    assert snap.insolvency_cases == []


async def test_company_in_liquidation_has_insolvency_case_and_overdue_flags():
    snap = await snapshot_of(LIQUIDATION)

    assert snap.profile.status == "liquidation"
    assert snap.profile.jurisdiction == "scotland"
    assert snap.profile.accounts.overdue is True
    assert snap.profile.confirmation_statement.overdue is True
    assert snap.insolvency_status == ["liquidation"]
    [case] = snap.insolvency_cases
    assert case.type == "compulsory-liquidation"
    assert {d.type: d.date for d in case.dates}["wound-up-on"] == "2025-10-17"
    assert len(case.practitioners) == 2
    assert [n.name for n in snap.previous_names] == ["THE NATURAL BREAD COMPANY LIMITED"]


async def test_plc_with_no_charges_returns_an_empty_list():
    snap = await snapshot_of(PLC_NO_CHARGES)

    assert snap.profile.company_type == "plc"
    assert snap.charges == []
    assert len(snap.officers) == 52


# --- requests, paging and missing sub-resources -----------------------------------------------


async def test_insolvency_404_means_none_and_all_sub_resources_are_always_requested():
    ch = FixtureCH()
    async with make_client(ch) as client:
        snap = await build_snapshot(client, DISSOLVED)

    paths = [p for p, _ in ch.requests]
    assert f"/company/{DISSOLVED}/officers" in paths
    assert f"/company/{DISSOLVED}/charges" in paths
    assert f"/company/{DISSOLVED}/insolvency" in paths
    assert snap.insolvency_cases == []
    assert snap.insolvency_status == []


async def test_missing_officer_and_charge_lists_are_empty_not_errors():
    profile = json.loads((FIXTURES / f"company_{PLC}.json").read_text(encoding="utf-8"))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/company/{PLC}":
            return httpx.Response(200, json=profile)
        return httpx.Response(404)

    async with make_client(handler) as client:
        snap = await build_snapshot(client, PLC)

    assert snap.officers == []
    assert snap.charges == []
    assert snap.officers_active_count == 0


async def test_officers_are_fetched_page_by_page_until_total_results():
    profile = json.loads((FIXTURES / f"company_{PLC}.json").read_text(encoding="utf-8"))
    total = 250
    starts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/company/{PLC}":
            return httpx.Response(200, json=profile)
        if request.url.path == f"/company/{PLC}/officers":
            start = int(request.url.params["start_index"])
            size = int(request.url.params["items_per_page"])
            starts.append(start)
            items = [
                {
                    "name": f"OFFICER {i:03d}",
                    "officer_role": "director",
                    "appointed_on": "2000-01-01",
                }
                for i in range(start, min(start + size, total))
            ]
            return httpx.Response(
                200,
                json={
                    "items": items,
                    "total_results": total,
                    "active_count": 250,
                    "resigned_count": 0,
                },
            )
        return httpx.Response(404)

    async with make_client(handler) as client:
        snap = await build_snapshot(client, PLC)

    assert starts == [0, 100, 200]
    assert [o.name for o in snap.officers] == [f"OFFICER {i:03d}" for i in range(total)]


async def test_charges_are_fetched_page_by_page_too():
    profile = json.loads((FIXTURES / f"company_{PLC}.json").read_text(encoding="utf-8"))
    starts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/company/{PLC}":
            return httpx.Response(200, json=profile)
        if request.url.path == f"/company/{PLC}/charges":
            start = int(request.url.params["start_index"])
            starts.append(start)
            items = [
                {"charge_number": i, "status": "outstanding"}
                for i in range(start, min(start + 100, 130))
            ]
            return httpx.Response(200, json={"items": items, "total_count": 130})
        return httpx.Response(404)

    async with make_client(handler) as client:
        snap = await build_snapshot(client, PLC)

    assert starts == [0, 100]
    assert len(snap.charges) == 130


# --- profile mapping --------------------------------------------------------------------------


async def test_deprecated_flat_account_fields_are_used_when_nested_ones_are_missing():
    profile = {
        "company_number": "12345678",
        "company_name": "OLD SHAPE LTD",
        "accounts": {"next_due": "2030-01-31", "next_made_up_to": "2029-04-30", "overdue": True},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/company/12345678":
            return httpx.Response(200, json=profile)
        return httpx.Response(404)

    async with make_client(handler) as client:
        snap = await build_snapshot(client, "12345678")

    assert snap.profile.accounts.next_due == "2030-01-31"
    assert snap.profile.accounts.next_period_end == "2029-04-30"
    assert snap.profile.accounts.overdue is True
    assert snap.profile.confirmation_statement is None
    assert snap.registered_office is None


async def test_officer_records_carry_no_birth_date_address_or_cross_company_link():
    snap = await snapshot_of(PLC)

    assert set(snap.officers[0].model_dump()) == {
        "name",
        "role",
        "appointed_on",
        "appointed_before",
        "resigned_on",
        "nationality",
        "country_of_residence",
        "occupation",
    }


# --- errors and input handling ----------------------------------------------------------------


async def test_unknown_company_raises_not_found():
    async with make_client(FixtureCH()) as client:
        with pytest.raises(NotFoundError):
            await build_snapshot(client, "00000001")


async def test_malformed_number_is_rejected_without_calling_the_api():
    ch = FixtureCH()
    async with make_client(ch) as client:
        with pytest.raises(ValueError):
            await build_snapshot(client, "12-AB")
    assert ch.requests == []


async def test_short_numeric_number_is_padded():
    snap = await snapshot_of("445790")

    assert snap.profile.company_number == PLC


# --- text rendering ---------------------------------------------------------------------------


async def test_render_plc():
    text = render_snapshot(await snapshot_of(PLC))

    assert text.startswith("TESCO PLC (00445790)")
    assert "Incorporated:    1947-11-27" in text
    assert "Officers (11 active, 63 resigned per Companies House)" in text
    assert "Charges (9)" in text
    assert "none recorded" in text  # insolvency


async def test_render_dissolved_does_not_claim_current_officers():
    text = render_snapshot(await snapshot_of(DISSOLVED))

    assert "Current: none" in text
    assert "no resignation recorded" in text
    assert "Ceased:          2026-08-11" in text


async def test_render_flags_overdue_filings_and_shows_the_insolvency_case():
    text = render_snapshot(await snapshot_of(LIQUIDATION))

    assert text.count("[OVERDUE]") == 2
    assert "compulsory-liquidation" in text
    assert "status: liquidation" in text
