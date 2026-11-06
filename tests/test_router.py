"""The API-first router: each route, and that the structured routes fetch no filing or document.

Expected values were read off the raw recorded JSON (officer and PSC dates), not off the router.
"""

from datetime import date

import httpx
import pytest
from langsmith import tracing_context
from test_psc import FixtureCH, make_client

from corpgraph.ch import NotFoundError
from corpgraph.models.qa import Period, QuestionPlan, RouteResult
from corpgraph.qa.router import PSC_REGISTER_START, Window, period_window, route_question

TODAY = date(2026, 11, 7)

TESCO_PLC = "00445790"  # 74 officers; the PSC register is empty (listed company)
TESCO_STORES = "00519500"  # owned by Tesco Holdings, owned by Tesco PLC
O2_NETWORKS = "02604351"  # O2 Holdings Limited until 2023-09-19, then Granstone Holdco Limited
CORNERSTONE = "08087551"  # three corporate PSCs, one ceased on 2021-03-26
SMALL_PRIVATE = "04095977"  # individual PSCs only, incorporated 2000-10-25
DISSOLVED = "13391258"  # incorporated 2021-05-12, dissolved 2026-08-11
LIQUIDATION = "SC241685"  # incorporated 2002-12-31, in compulsory liquidation


@pytest.fixture(autouse=True)
def no_tracing():
    # route_question is a traced step; a LANGSMITH_TRACING in the shell must not upload test runs.
    with tracing_context(enabled=False):
        yield


def plan(
    intent: str,
    kind: str = "none",
    *,
    year: int | None = None,
    end_year: int | None = None,
    as_of: str | None = None,
    focus: str | None = None,
    metric: str | None = None,
    answerable: bool = True,
    reason: str | None = None,
) -> QuestionPlan:
    return QuestionPlan(
        intent=intent,
        period=Period(kind=kind, year=year, end_year=end_year, as_of=as_of),
        metric=metric,
        ownership_focus=focus,
        answerable_in_principle=answerable,
        unanswerable_reason=reason,
    )


async def route(number: str, p: QuestionPlan, question: str | None = None, ch=None):
    ch = ch or FixtureCH()
    async with make_client(ch) as client:
        result = await route_question(client, number, p, question=question, today=TODAY)
    return result, ch


def paths(ch: FixtureCH) -> list[str]:
    return [path for path, _ in ch.requests]


def assert_no_documents(ch: FixtureCH) -> None:
    assert not [p for p in paths(ch) if "filing-history" in p or "document" in p]


# --- periods --------------------------------------------------------------------------------------


def test_period_windows():
    def window(**kw):
        return period_window(Period(**{"year": None, "end_year": None, "as_of": None, **kw}), TODAY)

    assert window(kind="none") is None
    assert window(kind="current") == Window(TODAY, TODAY)
    assert window(kind="year", year=2014) == Window(date(2014, 1, 1), date(2014, 12, 31))
    assert window(kind="range", year=2005, end_year=2010) == Window(
        date(2005, 1, 1), date(2010, 12, 31)
    )
    assert window(kind="date", as_of="2014-03-01") == Window(date(2014, 3, 1), date(2014, 3, 1))


# --- officers: answered from the officers list, no document fetched -------------------------------


async def test_directors_in_2014_are_answered_from_the_officers_list_without_any_document():
    result, ch = await route(TESCO_PLC, plan("officers", "year", year=2014))

    assert result.route == "officers"
    assert result.answered
    # Read off the raw JSON: 15 directors and 1 secretary overlap 2014; 4 were appointed in the
    # year and 2 resigned in it.
    assert result.answer == (
        "16 officers in office during 2014: 15 directors, 1 secretary. "
        "4 appointed and 2 resigned in that period."
    )
    assert len(result.facts) == 16
    assert "CLARKE, Philip Andrew — director, appointed 1998-11-16, resigned 2014-09-01" in (
        result.facts
    )
    assert set(paths(ch)) == {f"/company/{TESCO_PLC}", f"/company/{TESCO_PLC}/officers"}
    assert_no_documents(ch)


async def test_officers_on_a_date():
    result, _ = await route(TESCO_PLC, plan("officers", "date", as_of="2014-03-01"))

    assert result.answer == "12 officers in office on 2014-03-01: 11 directors, 1 secretary."
    # Resigned 2014-04-04, after the date; appointed 2013-09-02 and still in office.
    assert any(f.startswith("MCILWEE, Laurence Patrick") for f in result.facts)


async def test_current_officers_have_no_resignation_date():
    result, _ = await route(TESCO_PLC, plan("officers", "current"))

    assert result.answer == "11 officers in office currently: 10 directors, 1 secretary."
    assert not any("resigned" in f for f in result.facts)


async def test_an_officer_is_in_office_on_the_day_they_resign_and_the_day_they_are_appointed():
    # CLARKE resigned 2014-09-01; the 2013-09-02 appointment is ARMOUR.
    on_resignation, _ = await route(TESCO_PLC, plan("officers", "date", as_of="2014-09-01"))
    after, _ = await route(TESCO_PLC, plan("officers", "date", as_of="2014-09-02"))
    on_appointment, _ = await route(TESCO_PLC, plan("officers", "date", as_of="2013-09-02"))

    assert any(f.startswith("CLARKE") for f in on_resignation.facts)
    assert not any(f.startswith("CLARKE") for f in after.facts)
    assert any(f.startswith("ARMOUR") for f in on_appointment.facts)


async def test_officers_with_only_an_appointed_before_date_are_flagged_when_the_date_is_early():
    # 13 officers were appointed "before 1991-06-07" with no exact date.
    early, _ = await route(TESCO_PLC, plan("officers", "date", as_of="1990-06-01"))
    later, _ = await route(TESCO_PLC, plan("officers", "date", as_of="1993-01-01"))

    assert early.answer.startswith("13 officers in office on 1990-06-01")
    assert (
        len(early.caveats) == 1
        and "13 officers have no exact appointment date" in (early.caveats[0])
    )
    assert "appointed before 1991-06-07" in early.facts[0]
    # By 1993 they were certainly appointed, so there is nothing to caveat.
    assert later.answer.startswith("16 officers in office on 1993-01-01")
    assert later.caveats == []


async def test_nobody_in_office_says_so_and_warns_the_list_may_not_reach_back():
    result, _ = await route("12345678", plan("officers", "year", year=2010), ch=inline())

    assert result.route == "officers"
    assert result.answer == "Companies House lists no officer in office during 2010."
    assert result.facts == []
    assert any("may not reach back" in c for c in result.caveats)


async def test_current_officers_of_a_dissolved_company_are_those_in_office_at_dissolution():
    result, _ = await route(DISSOLVED, plan("officers", "current"))

    # One director resigned in 2024; the other has no resignation date because the company was
    # dissolved on 2026-08-11 (Companies House leaves it empty then).
    assert result.answer == "1 officer in office at dissolution on 2026-08-11: 1 director."
    assert any("dissolved on 2026-08-11" in c for c in result.caveats)


async def test_a_period_after_dissolution_has_no_officers_and_fetches_no_officer_list():
    result, ch = await route(DISSOLVED, plan("officers", "date", as_of="2026-09-01"))

    assert result.route == "officers"
    assert "dissolved on 2026-08-11" in result.answer
    assert paths(ch) == [f"/company/{DISSOLVED}"]


# --- ownership: PSC register ----------------------------------------------------------------------


async def test_current_owner_comes_from_the_psc_register():
    result, ch = await route(TESCO_STORES, plan("ownership", "current", focus="any_owner"))

    assert result.route == "psc_register"
    assert result.answer == "1 owner on the PSC register currently: Tesco Holdings Limited."
    assert result.facts == [
        "Tesco Holdings Limited (company or entity) — ownership of shares 75 to 100 percent; "
        "voting rights 75 to 100 percent; right to appoint and remove directors, "
        "notified 2016-04-06"
    ]
    assert_no_documents(ch)


async def test_owner_at_a_past_date_uses_notified_and_ceased_dates():
    # O2 Holdings Limited was a PSC from 2016-04-06 to 2023-09-19; Granstone Holdco from then.
    before, _ = await route(O2_NETWORKS, plan("ownership", "date", as_of="2020-06-30"))
    after, _ = await route(O2_NETWORKS, plan("ownership", "date", as_of="2024-01-01"))
    handover, _ = await route(O2_NETWORKS, plan("ownership", "year", year=2023))

    assert before.answer == "1 owner on the PSC register on 2020-06-30: O2 Holdings Limited."
    assert "ceased 2023-09-19" in before.facts[0]
    assert after.answer == "1 owner on the PSC register on 2024-01-01: Granstone Holdco Limited."
    # Both were on the register at some point in 2023.
    assert handover.answer.startswith("2 owners on the PSC register during 2023:")


async def test_ownership_range_and_transition_day_include_both_owners():
    day, _ = await route(CORNERSTONE, plan("ownership", "date", as_of="2021-03-26"))
    earlier, _ = await route(CORNERSTONE, plan("ownership", "date", as_of="2020-01-01"))

    assert day.answer.startswith("3 owners")  # Vodafone ceased and Central Tower notified that day
    assert earlier.answer.startswith("2 owners")
    assert not any("Central Tower" in f for f in earlier.facts)


async def test_immediate_parent_keeps_companies_and_drops_individuals():
    result, _ = await route(TESCO_STORES, plan("ownership", "current", focus="immediate_parent"))
    assert (
        result.answer == "1 immediate parent on the PSC register currently: Tesco Holdings Limited."
    )
    assert any("over 25%" in c for c in result.caveats)


async def test_immediate_parent_of_a_company_owned_by_an_individual_says_there_is_no_parent():
    result, _ = await route(
        SMALL_PRIVATE, plan("ownership", "date", as_of="2020-01-01", focus="immediate_parent")
    )

    assert result.route == "psc_register"
    assert result.answer.startswith("No parent company is on the PSC register on 2020-01-01")
    assert "1 individual" in result.answer


async def test_ownership_before_the_psc_register_falls_through_to_the_filings():
    for p in (
        plan("ownership", "year", year=2012, focus="any_owner"),
        plan("ownership", "year", year=2016, focus="any_owner"),  # starts before 6 April 2016
        plan("ownership", "none", focus="any_owner"),
    ):
        result, ch = await route(O2_NETWORKS, p)
        assert result.route == "filings", p
        assert "April 2016" in result.reason
        # Decided from the plan and the profile alone: the PSC register was not even read.
        assert paths(ch) == [f"/company/{O2_NETWORKS}"]


async def test_the_first_day_of_the_psc_register_is_covered():
    assert PSC_REGISTER_START == date(2016, 4, 6)
    result, _ = await route(
        O2_NETWORKS, plan("ownership", "date", as_of="2016-04-06", focus="any_owner")
    )
    assert result.route == "psc_register"


async def test_a_register_with_only_a_statement_answers_with_the_statement():
    result, _ = await route(DISSOLVED, plan("ownership", "current", focus="any_owner"))

    assert result.route == "psc_register"
    assert result.answer.startswith("The PSC register has no person with significant control")
    assert "no registrable person" in result.facts[0]


async def test_a_register_with_nothing_for_the_period_falls_through():
    result, _ = await route(TESCO_PLC, plan("ownership", "current", focus="any_owner"))

    assert result.route == "filings"
    assert "no one in control" in result.reason


# --- ownership: ultimate parent -------------------------------------------------------------------


async def test_current_ultimate_parent_is_the_top_of_the_ownership_chain():
    result, ch = await route(TESCO_STORES, plan("ownership", "current", focus="ultimate_parent"))

    assert result.route == "ownership_chain"
    assert result.answer == "1 ultimate controlling party found on the PSC registers: TESCO PLC."
    assert result.facts == ["TESCO PLC (00445790) [active] [no active PSC above it]"]
    assert_no_documents(ch)


async def test_a_past_ultimate_parent_goes_to_the_filings_without_reading_any_register():
    result, ch = await route(
        O2_NETWORKS, plan("ownership", "year", year=2012, focus="ultimate_parent")
    )

    assert result.route == "filings"
    assert paths(ch) == [f"/company/{O2_NETWORKS}"]


async def test_ultimate_parent_of_a_company_with_no_psc_falls_through_and_quotes_the_statement():
    result, _ = await route(DISSOLVED, plan("ownership", "current", focus="ultimate_parent"))

    assert result.route == "filings"
    assert "no active PSC" in result.reason
    assert "no registrable person" in result.reason


# --- status events, address, other ----------------------------------------------------------------


async def test_status_event_timeline_comes_from_the_profile_and_insolvency_data():
    result, ch = await route(LIQUIDATION, plan("status_event", "none"))

    assert result.route == "company_profile"
    assert result.answer == (
        "BAKERY ANDANTE LIMITED: status liquidation; insolvency status: liquidation."
    )
    assert result.facts == [
        "2002-12-31: incorporated",
        "2011-09-12: name 'THE NATURAL BREAD COMPANY LIMITED' ceased (2002-12-31 to 2011-09-12)",
        "2025-10-17: insolvency (compulsory liquidation), petitioned on",
        "2025-10-17: insolvency (compulsory liquidation), wound up on",
    ]
    assert_no_documents(ch)


async def test_status_in_a_past_year_keeps_only_events_up_to_its_end():
    in_2005, _ = await route(LIQUIDATION, plan("status_event", "year", year=2005))
    in_2011, _ = await route(LIQUIDATION, plan("status_event", "year", year=2011))

    assert in_2005.answer.startswith("It existed throughout that period.")
    # The 2025 liquidation and the 2011 name change had not happened by the end of 2005.
    assert in_2005.facts == ["2002-12-31: incorporated"]
    assert [f[:10] for f in in_2011.facts] == ["2002-12-31", "2011-09-12"]
    assert in_2005.caveats  # the current status is not the status then


async def test_a_company_dissolved_before_the_period_says_so():
    result, _ = await route(DISSOLVED, plan("status_event", "date", as_of="2026-09-01"))

    assert result.answer.startswith("It had been dissolved on 2026-08-11 before then.")
    assert "2026-08-11: dissolved" in result.facts


async def test_current_registered_office_comes_from_the_profile():
    result, ch = await route(LIQUIDATION, plan("address", "current"))

    assert result.route == "company_profile"
    assert result.answer == "Registered office: 8 Walker Street, Edinburgh, EH3 7LA."
    assert paths(ch) == [f"/company/{LIQUIDATION}"]


async def test_a_past_address_falls_through_to_the_filings():
    result, ch = await route(LIQUIDATION, plan("address", "year", year=2013))

    assert result.route == "filings"
    assert "change-of-address" in result.reason
    assert paths(ch) == [f"/company/{LIQUIDATION}"]


async def test_other_questions_get_the_profile_fields():
    result, _ = await route(SMALL_PRIVATE, plan("other", "current"))

    assert result.route == "company_profile"
    assert "SIC codes: 46390" in result.facts
    assert "Company type: ltd" in result.facts


async def test_financial_figures_always_need_the_filings():
    result, ch = await route(
        TESCO_PLC, plan("financial_figure", "year", year=2015, metric="turnover")
    )

    assert result.route == "filings"
    assert not result.answered
    assert "accounts" in result.reason
    assert paths(ch) == [f"/company/{TESCO_PLC}"]


# --- refusals -------------------------------------------------------------------------------------


async def test_a_plan_that_is_not_answerable_is_refused_without_calling_companies_house():
    result, ch = await route(
        TESCO_PLC,
        plan(
            "financial_figure",
            "year",
            year=2014,
            metric="turnover",
            answerable=False,
            reason="UK accounts are annual, so there is no quarterly figure.",
        ),
    )

    assert result.route == "refused"
    assert result.reason == "UK accounts are annual, so there is no quarterly figure."
    assert ch.requests == []


@pytest.mark.parametrize(
    "question",
    [
        "What other companies does the director John Smith run?",
        "What other directorships does she hold?",
        "How many companies does the chairman direct?",
        "What is the director's date of birth?",
        "Where does the CEO live?",
    ],
)
async def test_questions_about_a_person_are_refused_even_when_the_planner_missed_it(question):
    # The planner read the John Smith question as 'officers, answerable' (EVALS.md, run 2).
    result, ch = await route(TESCO_PLC, plan("officers", "current"), question=question)

    assert result.route == "refused"
    assert "rather than the company" in result.reason
    assert ch.requests == []


@pytest.mark.parametrize(
    "question",
    [
        "Who were the directors in 2014?",
        "Which directors left between 2003 and 2006?",
        "Who is the owner?",
    ],
)
async def test_ordinary_questions_are_not_taken_for_person_questions(question):
    result, _ = await route(TESCO_PLC, plan("officers", "current"), question=question)
    assert result.route == "officers"


async def test_a_period_before_the_company_existed_is_refused_after_one_profile_call():
    result, ch = await route(DISSOLVED, plan("officers", "year", year=2019))

    assert result.route == "refused"
    assert "incorporated on 2021-05-12" in result.reason
    assert paths(ch) == [f"/company/{DISSOLVED}"]


async def test_a_financial_question_about_a_year_before_incorporation_is_refused_too():
    result, _ = await route(
        DISSOLVED, plan("financial_figure", "year", year=2010, metric="turnover")
    )
    assert result.route == "refused"


async def test_a_future_period_is_refused_without_calling_companies_house():
    result, ch = await route(TESCO_PLC, plan("officers", "year", year=2031))

    assert result.route == "refused"
    assert "future" in result.reason
    assert ch.requests == []


async def test_unknown_company_and_bad_number_raise():
    with pytest.raises(NotFoundError):
        await route("99999999", plan("address", "current"))
    with pytest.raises(ValueError):
        await route("not-a-number", plan("address", "current"))


# --- edge cases that no recorded company has ------------------------------------------------------


def inline(profile_extra=None, officers=(), pscs=()):
    """A one-company Companies House serving the given officers and PSCs."""
    profile = {
        "company_number": "12345678",
        "company_name": "EDGE CASES LTD",
        "company_status": "active",
        "date_of_creation": "1980-01-01",
        **(profile_extra or {}),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/company/12345678":
            return httpx.Response(200, json=profile)
        if path.endswith("/officers"):
            body = {"items": list(officers), "total_results": len(officers)}
        elif path.endswith("/persons-with-significant-control"):
            body = {"items": list(pscs), "total_results": len(pscs)}
        else:
            return httpx.Response(404)
        return httpx.Response(200, json=body)

    return handler


async def test_a_ceased_psc_with_no_cessation_date_is_left_out_and_reported():
    pscs = [
        {
            "kind": "individual-person-with-significant-control",
            "name": "A Person",
            "notified_on": "2017-01-01",
            "ceased": True,
            "natures_of_control": [],
        },
        {
            "kind": "corporate-entity-person-with-significant-control",
            "name": "Parent Ltd",
            "notified_on": "2017-01-01",
            "natures_of_control": [],
        },
    ]
    result, _ = await route(
        "12345678", plan("ownership", "current", focus="any_owner"), ch=inline(pscs=pscs)
    )

    assert result.answer == "1 owner on the PSC register currently: Parent Ltd."
    assert any("1 ceased PSC has no cessation date" in c for c in result.caveats)


async def test_a_super_secure_psc_is_reported_without_a_name():
    pscs = [
        {
            "kind": "super-secure-person-with-significant-control",
            "notified_on": "2017-01-01",
            "natures_of_control": [],
        }
    ]
    result, _ = await route(
        "12345678", plan("ownership", "current", focus="any_owner"), ch=inline(pscs=pscs)
    )

    assert "a person whose details are withheld by law" in result.answer
    assert result.facts[0].startswith("Name withheld (details withheld by law)")


async def test_officers_with_no_dates_at_all_are_kept_and_flagged():
    officers = [{"name": "NO DATES", "officer_role": "director"}]
    result, _ = await route(
        "12345678", plan("officers", "year", year=2010), ch=inline(officers=officers)
    )

    assert result.answer.startswith("1 officer in office during 2010")
    assert "appointment date not recorded" in result.facts[0]
    assert len(result.caveats) == 1


def test_the_result_model_separates_answers_from_fall_throughs():
    assert RouteResult(route="officers", answer="x").answered
    assert not RouteResult(route="filings", reason="y").answered
    assert not RouteResult(route="refused", reason="z").answered
