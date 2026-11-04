import json
import re
from pathlib import Path
from urllib.parse import urlencode

import httpx
import pytest
from test_psc import make_client

from corpgraph.ch import NotFoundError
from corpgraph.filings import fetch_filing_history, fetch_filing_page, render_filings
from corpgraph.models import FilingHistory

FIXTURES = Path(__file__).parent / "fixtures" / "ch"


class FixtureCH:
    """Serves recorded responses, named like the client's record mode names them (path plus the
    sorted query), so filtered lists have their own files. No recording is a 404."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, str]]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        self.requests.append((request.url.path, params))
        key = request.url.path
        if params:
            key += "?" + urlencode(sorted(params.items()))
        path = FIXTURES / (re.sub(r"[^A-Za-z0-9._-]+", "_", key.strip("/")) + ".json")
        if not path.exists():
            return httpx.Response(404)
        return httpx.Response(200, json=json.loads(path.read_text(encoding="utf-8")))

    def history_requests(self) -> list[dict[str, str]]:
        return [p for path, p in self.requests if path.endswith("/filing-history")]


def history_from(items: list[dict], total: int | None = None):
    """A fake Companies House serving one inline filing-history page."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/filing-history"):
            return httpx.Response(
                200,
                json={
                    "items": items,
                    "total_count": len(items) if total is None else total,
                    "start_index": 0,
                    "items_per_page": 100,
                },
            )
        return httpx.Response(200, json={"company_name": "X"})

    return handler


def raw_filing(**fields) -> dict:
    return {
        "transaction_id": "T1",
        "type": "AA",
        "date": "2020-01-01",
        "category": "accounts",
        "description": "accounts-with-accounts-type-micro-entity",
        "links": {"self": "/company/01234567/filing-history/T1"},
        **fields,
    }


async def only_item(raw: dict):
    async with make_client(history_from([raw])) as client:
        return (await fetch_filing_page(client, "01234567")).items[0]


# --- pagination, on a company with 100+ filings ------------------------------------------------


async def test_a_company_with_114_filings_is_walked_in_two_pages():
    ch = FixtureCH()
    async with make_client(ch) as client:
        history = await fetch_filing_history(client, "07086916")

    assert history.total_count == 114
    assert len(history.items) == 114
    # 114 distinct transactions: the second page starts where the first stopped.
    assert len({i.transaction_id for i in history.items}) == 114
    assert [p["start_index"] for p in ch.history_requests()] == ["0", "100"]
    # Newest first, as Companies House returns it.
    assert history.items[0].date == "2026-10-05"
    assert history.items[-1].date == "2009-11-25"
    dates = [i.date for i in history.items]
    assert dates == sorted(dates, reverse=True)


async def test_one_page_reports_where_it_sits_in_the_whole_list():
    async with make_client(FixtureCH()) as client:
        page = await fetch_filing_page(client, "07086916", start_index=100, items_per_page=100)

    assert (page.total_count, page.start_index, page.items_per_page) == (114, 100, 100)
    assert len(page.items) == 14
    assert page.items[0].transaction_id == "MzAxNTMwMjU2OGFkaXF6a2N4"


async def test_a_huge_history_is_only_fetched_a_page_at_a_time():
    ch = FixtureCH()
    async with make_client(ch) as client:
        page = await fetch_filing_page(client, "00445790", items_per_page=100)

    assert page.total_count == 8372
    assert len(page.items) == 100
    assert len(ch.history_requests()) == 1


# --- accounts, made-up date and document availability ------------------------------------------


async def test_accounts_filter_is_sent_and_only_real_accounts_get_a_made_up_date():
    ch = FixtureCH()
    async with make_client(ch) as client:
        history = await fetch_filing_history(client, "00024511", categories=["accounts"])

    assert ch.history_requests()[0]["category"] == "accounts"
    # 46 accounts-category filings: 42 AA + 1 AAMD (amended accounts) + 3 AA01 (accounting date
    # changes), counted from the raw JSON.
    assert history.total_count == len(history.items) == 46
    assert len(history.accounts) == 43
    assert {i.type for i in history.items if i.made_up_date is None} == {"AA01"}


async def test_made_up_date_is_the_period_end_not_the_filing_date():
    async with make_client(FixtureCH()) as client:
        history = await fetch_filing_history(client, "00024511", categories=["accounts"])

    newest = history.items[0]
    assert (newest.type, newest.date, newest.made_up_date) == ("AA", "2026-06-06", "2026-01-04")
    assert newest.accounts_type == "group"
    amended = next(i for i in history.items if i.type == "AAMD")
    assert (amended.made_up_date, amended.accounts_type) == ("2022-01-02", "group")
    # 1987 accounts, from before accounts types were recorded.
    old = next(i for i in history.items if i.date == "1987-10-13")
    assert old.made_up_date == "1987-05-03"
    assert old.accounts_type is None


async def test_a_change_of_accounting_date_is_not_treated_as_accounts():
    async with make_client(FixtureCH()) as client:
        history = await fetch_filing_history(client, "00024511", categories=["accounts"])

    change = next(i for i in history.items if i.type == "AA01" and i.date == "2021-02-12")
    assert change.made_up_date is None
    assert change.accounts_type is None
    # The raw values are still there for anyone who wants them.
    assert change.description_values == {"made_up_date": "2021-04-30", "new_date": "2020-12-31"}
    assert change.action_date == "2020-12-31"


async def test_an_annual_return_is_not_accounts_even_with_a_made_up_date():
    item = await only_item(
        raw_filing(
            type="AR01",
            category="annual-return",
            description="annual-return-company-with-made-up-date-full-list-shareholders",
            description_values={"made_up_date": "2015-06-01"},
        )
    )

    assert item.made_up_date is None


async def test_document_availability_and_id_come_from_the_document_link():
    async with make_client(FixtureCH()) as client:
        page = await fetch_filing_page(client, "00445790", items_per_page=100)

    accounts = [i for i in page.items if i.category == "accounts"]
    assert [(a.date, a.made_up_date) for a in accounts] == [
        ("2026-07-25", "2026-02-28"),
        ("2025-07-15", "2025-02-26"),
    ]
    assert all(a.has_document and a.pages in (236, 250) for a in accounts)
    # The id is the last part of ".../document/<id>"; the raw JSON ends ...v96C0Yuxb-wNWhAqNezY.
    assert accounts[0].document_id.endswith("v96C0Yuxb-wNWhAqNezY")
    assert "/" not in accounts[0].document_id
    # Seven of the 100 are annotation entries with no document.
    no_doc = [i for i in page.items if not i.has_document]
    assert len(no_doc) == 7
    assert {i.type for i in no_doc} == {"ANNOTATION"}
    assert all(i.document_id is None for i in no_doc)


async def test_has_document_is_part_of_the_serialised_item():
    item = await only_item(
        raw_filing(links={"document_metadata": "https://document-api.test/document/abc123"})
    )

    assert item.model_dump()["has_document"] is True
    assert item.document_id == "abc123"


async def test_paper_filing_annotations_and_legacy_values_are_kept():
    item = await only_item(
        raw_filing(
            type="363a",
            category="annual-return",
            description="legacy",
            description_values={"description": "Return made up to 01/06/94; full list of members"},
            paper_filed=True,
            pages=3,
            annotations=[{"annotation": "Part unavailable", "date": "2026-08-19"}],
        )
    )

    assert item.paper_filed is True
    assert item.pages == 3
    assert item.description_values["description"].startswith("Return made up to")
    assert [(a.text, a.date) for a in item.annotations] == [("Part unavailable", "2026-08-19")]


async def test_a_bare_filing_with_only_the_required_fields_still_parses():
    item = await only_item({"transaction_id": "T9", "type": "X", "date": "2001-01-01"})

    assert item.category is None
    assert item.description is None
    assert item.description_values == {}
    assert item.paper_filed is False
    assert item.pages is None
    assert item.has_document is False


async def test_old_balance_sheet_filing_has_no_made_up_date():
    item = await only_item(
        raw_filing(type="BS", description="accounts-balance-sheet", description_values=None)
    )

    assert item.made_up_date is None
    assert item.accounts_type is None


# --- unknown companies and bad input -----------------------------------------------------------


async def test_unknown_company_is_not_found_even_though_the_list_answers_200():
    # Companies House answers 200 with no filings for a number that does not exist; the profile
    # lookup that follows an empty list is what says so.
    async with make_client(FixtureCH()) as client:
        with pytest.raises(NotFoundError):
            await fetch_filing_page(client, "00000001", items_per_page=100)
        with pytest.raises(NotFoundError):
            await fetch_filing_history(client, "00000001")


async def test_an_unknown_category_on_a_real_company_is_an_empty_list_not_an_error():
    async with make_client(FixtureCH()) as client:
        history = await fetch_filing_page(client, "00445790", categories=["bogus"])

    assert history.total_count == 0
    assert history.items == []


async def test_a_non_empty_list_costs_no_profile_lookup():
    ch = FixtureCH()
    async with make_client(ch) as client:
        await fetch_filing_page(client, "07086916", items_per_page=100)

    assert [path for path, _ in ch.requests] == ["/company/07086916/filing-history"]


async def test_bad_arguments_raise_value_error_without_calling_the_api():
    ch = FixtureCH()
    async with make_client(ch) as client:
        for bad in (
            {"company_number": "12-AB"},
            {"company_number": "07086916", "items_per_page": 0},
            {"company_number": "07086916", "items_per_page": 101},
            {"company_number": "07086916", "start_index": -1},
        ):
            with pytest.raises(ValueError):
                await fetch_filing_page(client, **bad)
        with pytest.raises(ValueError):
            await fetch_filing_history(client, "12-AB")

    assert ch.requests == []


async def test_short_numeric_number_is_padded():
    async with make_client(FixtureCH()) as client:
        page = await fetch_filing_page(client, "7086916", items_per_page=100)

    assert page.company_number == "07086916"


# --- rendering ---------------------------------------------------------------------------------


async def test_render_shows_made_up_date_document_kind_and_position():
    items = [
        raw_filing(
            description_values={"made_up_date": "2019-12-31"},
            links={"document_metadata": "https://document-api.test/document/abc"},
        ),
        raw_filing(
            transaction_id="T2",
            type="AAMD",
            description="accounts-amended-with-accounts-type-full",
            description_values={"made_up_date": "2018-12-31"},
            paper_filed=True,
            links={"document_metadata": "https://document-api.test/document/def"},
        ),
        raw_filing(
            transaction_id="T3",
            type="224",
            description="legacy",
            description_values={"description": "Accounting reference date notified as 31/03"},
        ),
    ]
    async with make_client(history_from(items, total=40)) as client:
        text = render_filings(await fetch_filing_page(client, "01234567"))

    lines = text.splitlines()
    assert lines[0].split()[:3] == ["Filed", "Type", "Category"]
    assert "2019-12-31" in lines[1] and "pdf" in lines[1]
    assert "accounts: micro-entity" in lines[1]
    assert "scan" in lines[2] and "amended accounts: full" in lines[2]
    assert "Accounting reference date notified as 31/03" in lines[3]
    assert lines[-1] == "Showing 1-3 of 40."


def test_render_of_an_empty_list_says_so():
    empty = FilingHistory(
        company_number="01234567", total_count=0, start_index=0, items_per_page=25
    )

    assert render_filings(empty) == "No filings to show (0 matching)."
