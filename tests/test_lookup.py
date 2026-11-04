import json
from pathlib import Path

import httpx
import pytest

from corpgraph.ch import CompaniesHouseClient
from corpgraph.lookup import lookup_company, normalise_company_number

FIXTURES = Path(__file__).parent / "fixtures" / "ch"


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def make_client(handler) -> CompaniesHouseClient:
    return CompaniesHouseClient(
        "test-key", "https://ch.test", transport=httpx.MockTransport(handler)
    )


class FakeCH:
    """Serves recorded Companies House fixtures and remembers which paths were requested."""

    def __init__(self) -> None:
        self.paths: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(request.url.path)
        if request.url.path == "/company/00445790":
            return httpx.Response(200, json=fixture("company_00445790.json"))
        if request.url.path == "/search/companies":
            q = request.url.params["q"]
            if q == "tesco":
                return httpx.Response(
                    200, json=fixture("search_companies_items_per_page_3_q_tesco.json")
                )
            return httpx.Response(
                200,
                json=fixture("search_companies_items_per_page_3_q_zzzqqxxnonexistent9981.json"),
            )
        return httpx.Response(404)


# --- number lookup ------------------------------------------------------------------------


async def test_exact_number_returns_the_company_without_searching():
    ch = FakeCH()
    async with make_client(ch) as client:
        result = await lookup_company(client, company_number="00445790")

    assert result.status == "found"
    assert result.company.company_number == "00445790"
    assert result.company.name == "TESCO PLC"
    assert result.company.status == "active"
    assert result.company.company_type == "plc"
    assert (
        result.company.address
        == "Tesco House, Shire Park, Kestrel Way, Welwyn Garden City, AL7 1GA"
    )
    assert ch.paths == ["/company/00445790"]


async def test_number_wins_over_name():
    ch = FakeCH()
    async with make_client(ch) as client:
        result = await lookup_company(client, name="something else", company_number="445790")

    assert result.status == "found"
    assert result.company.name == "TESCO PLC"
    assert "/search/companies" not in ch.paths


async def test_unknown_number_is_not_found_and_does_not_fall_back_to_name():
    ch = FakeCH()
    async with make_client(ch) as client:
        result = await lookup_company(client, name="tesco", company_number="00000000")

    assert result.status == "not_found"
    assert result.company is None
    assert "/search/companies" not in ch.paths


async def test_malformed_number_is_rejected_without_calling_the_api():
    ch = FakeCH()
    async with make_client(ch) as client:
        result = await lookup_company(client, company_number="12-AB")

    assert result.status == "invalid_input"
    assert ch.paths == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("00445790", "00445790"),
        ("445790", "00445790"),
        (" 4457 90 ", "00445790"),
        ("sc123456", "SC123456"),
        ("SC 123456", "SC123456"),
        ("123456789", None),
        ("S123456", None),
        ("ABC12345", None),
        ("", None),
    ],
)
def test_normalise_company_number(raw, expected):
    assert normalise_company_number(raw) == expected


# --- name search --------------------------------------------------------------------------


async def test_ambiguous_name_returns_ranked_candidates_in_companies_house_order():
    expected = fixture("search_companies_items_per_page_3_q_tesco.json")
    async with make_client(FakeCH()) as client:
        result = await lookup_company(client, name="tesco")

    assert result.status == "candidates"
    assert result.company is None
    assert len(result.candidates) > 1
    assert [c.company_number for c in result.candidates] == [
        i["company_number"] for i in expected["items"]
    ]
    assert result.total_candidates == expected["total_results"]
    first = result.candidates[0]
    assert first.name == "TESCO PLC"
    assert first.matched_on == "TESCO STORES (HOLDINGS) PUBLIC LIMITED COMPANY"


async def test_single_name_hit_is_still_a_candidate_never_auto_picked():
    only = fixture("search_companies_items_per_page_3_q_tesco.json")["items"][0]
    body = {"items": [only], "total_results": 1}

    async with make_client(lambda request: httpx.Response(200, json=body)) as client:
        result = await lookup_company(client, name="tesco plc")

    assert result.status == "candidates"
    assert result.company is None
    assert [c.company_number for c in result.candidates] == ["00445790"]


async def test_name_with_no_matches_is_not_found():
    async with make_client(FakeCH()) as client:
        result = await lookup_company(client, name="zzzqqxxnonexistent9981")

    assert result.status == "not_found"
    assert result.candidates == []


# --- input validation ---------------------------------------------------------------------


@pytest.mark.parametrize("kwargs", [{}, {"name": ""}, {"name": "   ", "company_number": " "}])
async def test_missing_name_and_number_is_invalid(kwargs):
    ch = FakeCH()
    async with make_client(ch) as client:
        result = await lookup_company(client, **kwargs)

    assert result.status == "invalid_input"
    assert ch.paths == []


@pytest.mark.parametrize("country", ["United States", "DE", "france"])
async def test_non_uk_country_is_clearly_unsupported(country):
    ch = FakeCH()
    async with make_client(ch) as client:
        result = await lookup_company(client, name="tesco", country=country)

    assert result.status == "unsupported_country"
    assert "not supported yet" in result.message
    assert ch.paths == []


@pytest.mark.parametrize("country", [None, "", "UK", "United Kingdom", "Scotland"])
async def test_uk_country_values_are_accepted(country):
    async with make_client(FakeCH()) as client:
        result = await lookup_company(client, name="tesco", country=country)

    assert result.status == "candidates"
