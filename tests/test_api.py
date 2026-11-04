import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from test_documents import (
    BOTH_DOC,
    BOTH_TX,
    NO_DOC_TX,
    PDF_BYTES,
    PDF_ONLY_TX,
    XHTML_BYTES,
    DocumentsCH,
)

from corpgraph.api import main
from corpgraph.api.main import app, get_ch_client, get_document_store
from corpgraph.ch import CompaniesHouseClient
from corpgraph.config import Settings
from corpgraph.filings import DocumentStore

FIXTURES = Path(__file__).parent / "fixtures" / "ch"

SEARCH_FIXTURES = {
    "tesco": "search_companies_items_per_page_3_q_tesco.json",
    "zzzqqxxnonexistent9981": "search_companies_items_per_page_3_q_zzzqqxxnonexistent9981.json",
}


def fixture_ch(request: httpx.Request) -> httpx.Response:
    """Serves recorded Companies House responses; anything with no recording is a 404."""
    if request.url.path == "/search/companies":
        name = SEARCH_FIXTURES.get(request.url.params["q"])
    else:
        name = request.url.path.strip("/").replace("/", "_")
        # Same naming as the client's record mode: the query parameters, sorted by name.
        for key, value in sorted(request.url.params.items()):
            name += f"_{key}_{value}"
        name += ".json"
    path = FIXTURES / name if name else None
    if path is None or not path.exists():
        return httpx.Response(404)
    return httpx.Response(200, json=json.loads(path.read_text(encoding="utf-8")))


def api(handler=fixture_ch) -> TestClient:
    # max_retries=0 so an error status from the fake upstream surfaces at once.
    client = CompaniesHouseClient(
        "test-key", "https://ch.test", transport=httpx.MockTransport(handler), max_retries=0
    )
    app.dependency_overrides[get_ch_client] = lambda: client
    return TestClient(app)


@pytest.fixture(autouse=True)
def _reset_overrides():
    yield
    app.dependency_overrides.clear()


# --- GET /companies/search --------------------------------------------------------------------


def test_search_returns_ranked_candidates_and_never_picks_one():
    response = api().get("/companies/search", params={"q": "tesco"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "candidates"
    assert body["company"] is None
    assert body["candidates"]
    assert {"company_number", "name", "status"} <= set(body["candidates"][0])


def test_search_with_no_matches_is_a_normal_answer_not_an_error():
    response = api().get("/companies/search", params={"q": "zzzqqxxnonexistent9981"})

    assert response.status_code == 200
    assert response.json()["status"] == "not_found"
    assert response.json()["candidates"] == []


def test_search_requires_a_non_blank_query():
    http = api()

    assert http.get("/companies/search").status_code == 422
    assert http.get("/companies/search", params={"q": "   "}).status_code == 422


def test_search_rejects_a_non_uk_country():
    response = api().get("/companies/search", params={"q": "tesco", "country": "France"})

    assert response.status_code == 400
    assert "not supported" in response.json()["detail"]


def test_search_accepts_uk_country_aliases():
    response = api().get("/companies/search", params={"q": "tesco", "country": "gb"})

    assert response.status_code == 200


# --- GET /companies/{number} ------------------------------------------------------------------


def test_snapshot_by_number():
    response = api().get("/companies/00445790")

    assert response.status_code == 200
    body = response.json()
    assert body["profile"]["name"] == "TESCO PLC"
    assert len(body["charges"]) == 9
    assert body["officers_active_count"] == 11
    assert len(body["officers"]) == 74


def test_snapshot_pads_a_short_numeric_number():
    response = api().get("/companies/445790")

    assert response.status_code == 200
    assert response.json()["profile"]["company_number"] == "00445790"


def test_snapshot_of_a_company_in_liquidation_includes_the_insolvency_case():
    body = api().get("/companies/SC241685").json()

    assert body["insolvency_status"] == ["liquidation"]
    assert body["insolvency_cases"][0]["type"] == "compulsory-liquidation"


def test_snapshot_of_an_unknown_company_is_404():
    response = api().get("/companies/00000001")

    assert response.status_code == 404
    assert "00000001" in response.json()["detail"]


def test_snapshot_of_a_malformed_number_is_422_without_calling_the_api():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(404)

    response = api(handler).get("/companies/12-AB")

    assert response.status_code == 422
    assert calls == []


def test_search_route_is_not_swallowed_by_the_number_route():
    # "search" is not a company number, so a mis-ordered route would answer 422 here, not 200.
    assert api().get("/companies/search", params={"q": "tesco"}).status_code == 200


# --- GET /companies/{number}/ownership --------------------------------------------------------


def test_ownership_returns_the_chain_as_a_graph():
    response = api().get("/companies/00519500/ownership")

    assert response.status_code == 200
    body = response.json()
    assert body["root_id"] == "company:00519500"
    assert [n["name"] for n in body["nodes"]] == [
        "TESCO STORES LIMITED",
        "TESCO HOLDINGS LIMITED",
        "TESCO PLC",
    ]
    assert [(e["owned_id"], e["owner_id"]) for e in body["edges"]] == [
        ("company:00519500", "company:00243011"),
        ("company:00243011", "company:00445790"),
    ]
    assert body["nodes"][2]["stop_reason"] == "no_active_psc"


def test_ownership_shows_a_shared_owner_once_with_two_edges():
    body = api().get("/companies/01900907/ownership").json()

    tfl = [n for n in body["nodes"] if n["name"] == "Transport For London"]
    assert len(tfl) == 1
    assert tfl[0]["kind"] == "legal_person"
    assert sum(e["owner_id"] == tfl[0]["id"] for e in body["edges"]) == 2


def test_ownership_pads_a_short_numeric_number():
    body = api().get("/companies/519500/ownership").json()

    assert body["root_id"] == "company:00519500"


def test_ownership_max_depth_limits_the_climb():
    body = api().get("/companies/00519500/ownership", params={"max_depth": 1}).json()

    assert body["max_depth"] == 1
    top = next(n for n in body["nodes"] if n["company_number"] == "00243011")
    assert top["stop_reason"] == "max_depth"
    assert len(body["edges"]) == 1


def test_ownership_rejects_a_max_depth_outside_the_allowed_range():
    http = api()

    assert http.get("/companies/00519500/ownership", params={"max_depth": -1}).status_code == 422
    assert http.get("/companies/00519500/ownership", params={"max_depth": 11}).status_code == 422
    assert http.get("/companies/00519500/ownership", params={"max_depth": "x"}).status_code == 422


def test_ownership_of_an_unknown_company_is_404():
    response = api().get("/companies/00000001/ownership")

    assert response.status_code == 404
    assert "00000001" in response.json()["detail"]


def test_ownership_of_a_malformed_number_is_422_without_calling_the_api():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(404)

    response = api(handler).get("/companies/12-AB/ownership")

    assert response.status_code == 422
    assert calls == []


def test_ownership_upstream_failures_map_to_503_and_502():
    url = "/companies/00519500/ownership"

    assert api(lambda r: httpx.Response(429)).get(url).status_code == 503
    assert api(lambda r: httpx.Response(500)).get(url).status_code == 502


# --- GET /companies/{number}/filings ----------------------------------------------------------


def test_filings_returns_a_page_with_its_position_in_the_whole_list():
    response = api().get("/companies/00445790/filings", params={"items_per_page": 100})

    assert response.status_code == 200
    body = response.json()
    assert (body["total_count"], body["start_index"], body["items_per_page"]) == (8372, 0, 100)
    assert len(body["items"]) == 100
    first = body["items"][0]
    assert {"transaction_id", "type", "category", "date", "has_document"} <= set(first)


def test_filings_pages_with_start_index():
    http = api()

    second = http.get(
        "/companies/07086916/filings", params={"items_per_page": 100, "start_index": 100}
    )

    assert second.status_code == 200
    assert second.json()["start_index"] == 100
    assert len(second.json()["items"]) == 14


def test_filings_category_filter_gives_accounts_with_made_up_dates():
    response = api().get(
        "/companies/00024511/filings", params={"category": "accounts", "items_per_page": 100}
    )

    body = response.json()
    assert body["total_count"] == 46
    assert {i["category"] for i in body["items"]} == {"accounts"}
    assert body["items"][0]["made_up_date"] == "2026-01-04"
    assert body["items"][0]["accounts_type"] == "group"


def test_filings_forwards_a_comma_separated_category_filter_cleaned_up():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/filing-history"):
            seen.append(dict(request.url.params))
        return fixture_ch(request)

    api(handler).get("/companies/00445790/filings", params={"category": " accounts, ,officers "})

    assert seen[0]["category"] == "accounts,officers"


def test_filings_rejects_page_sizes_and_offsets_outside_the_allowed_range():
    http = api()
    url = "/companies/00445790/filings"

    assert http.get(url, params={"items_per_page": 0}).status_code == 422
    assert http.get(url, params={"items_per_page": 101}).status_code == 422
    assert http.get(url, params={"start_index": -1}).status_code == 422


def test_filings_of_an_unknown_company_is_404():
    response = api().get("/companies/00000001/filings")

    assert response.status_code == 404
    assert "00000001" in response.json()["detail"]


def test_filings_of_a_malformed_number_is_422_without_calling_the_api():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(404)

    response = api(handler).get("/companies/12-AB/filings")

    assert response.status_code == 422
    assert calls == []


def test_filings_upstream_failures_map_to_503_and_502():
    url = "/companies/00445790/filings"

    assert api(lambda r: httpx.Response(429)).get(url).status_code == 503
    assert api(lambda r: httpx.Response(500)).get(url).status_code == 502


# --- GET /filings/{transaction_id} and /filings/{transaction_id}/document ----------------------


def docs_api(tmp_path, ch: DocumentsCH | None = None) -> tuple[TestClient, DocumentsCH]:
    ch = ch or DocumentsCH()
    http = api(ch)
    app.dependency_overrides[get_document_store] = lambda: DocumentStore(tmp_path)
    return http, ch


def test_filing_metadata_says_which_formats_exist_including_ixbrl(tmp_path):
    http, ch = docs_api(tmp_path)

    both = http.get(f"/filings/{BOTH_TX}", params={"company_number": "13391258"})
    pdf_only = http.get(f"/filings/{PDF_ONLY_TX}", params={"company_number": "SC241685"})

    assert both.status_code == 200
    body = both.json()
    assert body["filing"]["made_up_date"] == "2022-05-31"
    assert body["document"]["document_id"] == BOTH_DOC
    assert (body["document"]["has_pdf"], body["document"]["has_ixbrl"]) == (True, True)
    assert pdf_only.json()["document"]["has_ixbrl"] is False
    # Looking is free: nothing was downloaded.
    assert ch.content_requests == []


def test_document_streams_the_pdf_inline_and_keeps_it_for_next_time(tmp_path):
    http, ch = docs_api(tmp_path)
    url = f"/filings/{BOTH_TX}/document"

    first = http.get(url, params={"company_number": "13391258"})
    second = http.get(url, params={"company_number": "13391258"})

    assert first.status_code == 200
    assert first.content == PDF_BYTES
    assert first.headers["content-type"] == "application/pdf"
    assert first.headers["content-disposition"].startswith("inline")
    assert second.content == PDF_BYTES
    assert len(ch.content_requests) == 1


def test_document_supports_range_requests_for_a_pdf_viewer(tmp_path):
    http, _ = docs_api(tmp_path)

    response = http.get(
        f"/filings/{BOTH_TX}/document",
        params={"company_number": "13391258"},
        headers={"Range": "bytes=0-7"},
    )

    assert response.status_code == 206
    assert response.content == PDF_BYTES[:8]


def test_document_can_be_fetched_as_ixbrl(tmp_path):
    http, _ = docs_api(tmp_path)

    response = http.get(
        f"/filings/{BOTH_TX}/document", params={"company_number": "13391258", "format": "xhtml"}
    )

    assert response.status_code == 200
    assert response.content == XHTML_BYTES
    assert response.headers["content-type"].startswith("application/xhtml+xml")


def test_a_format_the_filing_lacks_is_406_and_names_what_is_there(tmp_path):
    http, ch = docs_api(tmp_path)

    response = http.get(
        f"/filings/{PDF_ONLY_TX}/document", params={"company_number": "SC241685", "format": "xhtml"}
    )

    assert response.status_code == 406
    assert "available: pdf" in response.json()["detail"]
    assert ch.content_requests == []


def test_an_unknown_format_name_is_422(tmp_path):
    http, _ = docs_api(tmp_path)

    response = http.get(
        f"/filings/{BOTH_TX}/document", params={"company_number": "13391258", "format": "docx"}
    )

    assert response.status_code == 422


def test_a_filing_without_a_document_is_404_with_a_clear_message(tmp_path):
    http, _ = docs_api(tmp_path)

    for suffix in ("", "/document"):
        response = http.get(f"/filings/{NO_DOC_TX}{suffix}", params={"company_number": "00445790"})

        assert response.status_code == 404
        assert "no document" in response.json()["detail"]


def test_a_filing_is_only_found_under_its_own_company(tmp_path):
    http, _ = docs_api(tmp_path)

    response = http.get(f"/filings/{BOTH_TX}/document", params={"company_number": "00445790"})

    assert response.status_code == 404


def test_company_number_is_required_and_checked_before_any_call(tmp_path):
    http, ch = docs_api(tmp_path)

    assert http.get(f"/filings/{BOTH_TX}/document").status_code == 422
    assert http.get(f"/filings/{BOTH_TX}", params={"company_number": "12-AB"}).status_code == 422
    assert http.get("/filings/a%20b", params={"company_number": "13391258"}).status_code == 422
    assert ch.public.requests == []


def test_document_upstream_failures_map_to_503_and_502(tmp_path):
    for status, expected in ((429, 503), (500, 502)):
        http, _ = docs_api(tmp_path, ch=lambda r, s=status: httpx.Response(s))

        response = http.get(f"/filings/{BOTH_TX}/document", params={"company_number": "13391258"})

        assert response.status_code == expected


# --- upstream failures and configuration -------------------------------------------------------


def test_rate_limited_upstream_is_503():
    response = api(lambda request: httpx.Response(429)).get("/companies/00445790")

    assert response.status_code == 503


def test_upstream_server_error_is_502():
    response = api(lambda request: httpx.Response(500)).get("/companies/search?q=tesco")

    assert response.status_code == 502


def test_upstream_auth_failure_is_502_and_does_not_leak_details():
    response = api(lambda request: httpx.Response(401)).get("/companies/00445790")

    assert response.status_code == 502
    assert "401" not in response.text
    assert "key" not in response.text.lower()


def test_missing_api_key_is_503_but_health_still_works(monkeypatch):
    monkeypatch.setattr(main, "get_settings", lambda: Settings(ch_api_key=SecretStr("")))
    http = TestClient(app)

    response = http.get("/companies/00445790")

    assert response.status_code == 503
    assert "CORPGRAPH_CH_API_KEY" in response.json()["detail"]
    assert http.get("/health").status_code == 200
    assert not hasattr(app.state, "ch_client")
