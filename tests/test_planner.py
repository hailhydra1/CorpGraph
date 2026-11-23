import json
from datetime import date
from types import SimpleNamespace

import pytest
from langsmith import tracing_context
from pydantic import ValidationError

from corpgraph.config import Settings
from corpgraph.evals.planner import FIELDS, load_cases, summarise
from corpgraph.llm import LLM
from corpgraph.models.qa import Period, QuestionPlan
from corpgraph.qa import planner
from corpgraph.qa.planner import MAX_QUESTION_CHARS, plan_question

GROQ = "groq/openai/gpt-oss-20b"
GEMINI = "gemini/gemini-3.5-flash"
TODAY = date(2026, 6, 15)


@pytest.fixture(autouse=True)
def _tracing_off():
    with tracing_context(enabled=False):
        yield


def reply(payload: dict | str):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        model="served-model",
    )


class FakeProvider:
    """Answers each call with the next scripted reply for the model asked."""

    def __init__(self, script: dict[str, list]):
        self.script = {model: list(steps) for model, steps in script.items()}
        self.calls: list[dict] = []

    async def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.script[kwargs["model"]].pop(0)


def make_llm(script: dict[str, list]) -> tuple[LLM, FakeProvider]:
    provider = FakeProvider(script)
    settings = Settings(
        _env_file=None,
        groq_api_key="k1",
        gemini_api_key="k2",
        llm_models={"fast": [GROQ, GEMINI]},
        llm_retries=0,
    )
    return LLM(settings, completion=provider), provider


def plan_json(**overrides) -> dict:
    payload = {
        "intent": "ownership",
        "period": {"kind": "year", "year": 2012, "end_year": None, "as_of": None},
        "metric": None,
        "ownership_focus": "ultimate_parent",
        "answerable_in_principle": True,
        "unanswerable_reason": None,
    }
    payload.update(overrides)
    return payload


# -- Period ------------------------------------------------------------------------------------


def test_period_kinds_keep_only_the_fields_they_use():
    assert Period(kind="year", year=2012, end_year=2015, as_of=date(2001, 1, 1)).model_dump() == {
        "kind": "year",
        "year": 2012,
        "end_year": None,
        "as_of": None,
    }
    current = Period(kind="current", year=2012, end_year=None, as_of=None)
    assert current.year is None
    on_day = Period(kind="date", year=2014, end_year=None, as_of=date(2014, 3, 1))
    assert on_day.year is None and on_day.as_of == date(2014, 3, 1)


@pytest.mark.parametrize(
    "fields",
    [
        {"kind": "year", "year": None, "end_year": None, "as_of": None},
        {"kind": "range", "year": 2010, "end_year": None, "as_of": None},
        {"kind": "date", "year": None, "end_year": None, "as_of": None},
        {"kind": "range", "year": 2013, "end_year": 2010, "as_of": None},
        {"kind": "year", "year": 20, "end_year": None, "as_of": None},
        {"kind": "decade", "year": None, "end_year": None, "as_of": None},
    ],
)
def test_period_missing_or_implausible_values_are_rejected(fields):
    with pytest.raises(ValidationError):
        Period(**fields)


# -- QuestionPlan ------------------------------------------------------------------------------


def test_plan_clears_fields_that_do_not_belong_to_the_intent():
    plan = QuestionPlan(**plan_json(intent="officers", metric="turnover"))
    assert plan.metric is None and plan.ownership_focus is None


def test_plan_fills_the_defaults_a_downstream_step_relies_on():
    financial = QuestionPlan(**plan_json(intent="financial_figure", ownership_focus="any_owner"))
    assert financial.metric == "other" and financial.ownership_focus is None
    owners = QuestionPlan(**plan_json(ownership_focus=None))
    assert owners.ownership_focus == "any_owner"


def test_unanswerable_always_has_a_reason_and_answerable_never_does():
    no_reason = QuestionPlan(**plan_json(answerable_in_principle=False))
    assert no_reason.unanswerable_reason
    kept = QuestionPlan(**plan_json(answerable_in_principle=False, unanswerable_reason="Annual."))
    assert kept.unanswerable_reason == "Annual."
    stray = QuestionPlan(**plan_json(unanswerable_reason="leftover"))
    assert stray.unanswerable_reason is None


def test_comparable_leaves_out_the_free_text_reason():
    a = QuestionPlan(**plan_json(answerable_in_principle=False, unanswerable_reason="One."))
    b = QuestionPlan(**plan_json(answerable_in_principle=False, unanswerable_reason="Two."))
    assert a.comparable() == b.comparable()
    assert "unanswerable_reason" not in a.comparable()


def test_an_unknown_intent_is_rejected():
    with pytest.raises(ValidationError):
        QuestionPlan(**plan_json(intent="gossip"))


# -- plan_question -----------------------------------------------------------------------------


async def test_plan_question_sends_today_and_the_question_and_asks_for_the_schema():
    llm, provider = make_llm({GROQ: [reply(plan_json())]})
    result = await plan_question("Who was the ultimate parent in 2012?", today=TODAY, llm=llm)

    assert result.data.intent == "ownership"
    assert result.data.period.year == 2012
    call = provider.calls[0]
    assert call["response_format"] is QuestionPlan
    system, user = call["messages"]
    assert system["role"] == "system" and "2026-06-15" in system["content"]
    assert user == {"role": "user", "content": "Question: Who was the ultimate parent in 2012?"}
    assert call["max_tokens"] == planner.MAX_TOKENS


async def test_whitespace_in_the_question_is_collapsed():
    llm, provider = make_llm({GROQ: [reply(plan_json())]})
    await plan_question("  Who   owns\nit?  ", today=TODAY, llm=llm)
    assert provider.calls[0]["messages"][1]["content"] == "Question: Who owns it?"


async def test_a_plan_with_a_missing_year_counts_as_a_failure_and_the_next_model_is_tried():
    bad = plan_json(period={"kind": "year", "year": None, "end_year": None, "as_of": None})
    llm, provider = make_llm({GROQ: [reply(bad)], GEMINI: [reply(plan_json())]})
    result = await plan_question("Who was the ultimate parent in 2012?", today=TODAY, llm=llm)
    assert result.call.model == GEMINI and result.call.fell_back
    assert "QuestionPlan" in result.call.attempts[0].error


async def test_a_reply_that_is_not_json_is_a_failure_too():
    llm, _ = make_llm({GROQ: [reply("Sure! The parent is Acme.")], GEMINI: [reply(plan_json())]})
    result = await plan_question("Who owns it?", today=TODAY, llm=llm)
    assert result.call.model == GEMINI


def future_plan(year: int, reason: str = "The question is about a future year.") -> dict:
    return plan_json(
        intent="financial_figure",
        period={"kind": "year", "year": year, "end_year": None, "as_of": None},
        metric="turnover",
        ownership_focus=None,
        answerable_in_principle=False,
        unanswerable_reason=reason,
    )


@pytest.mark.parametrize(
    "reason",
    [
        "The question is about a future year.",
        "Profit before tax for 2026 is not yet available as the year has not completed.",
    ],
)
async def test_a_year_that_has_started_called_future_is_made_answerable_by_the_dates(reason):
    llm, provider = make_llm({GROQ: [reply(future_plan(2026, reason))]})
    result = await plan_question("What was the turnover in 2026?", today=TODAY, llm=llm)
    assert result.data.answerable_in_principle and result.data.unanswerable_reason is None
    assert result.data.period.year == 2026 and result.data.metric == "turnover"
    assert len(provider.calls) == 1  # no second model call: the dates decide


async def test_a_past_date_called_future_is_made_answerable_too():
    plan = future_plan(2026)
    plan["period"] = {"kind": "date", "year": None, "end_year": None, "as_of": "2026-02-28"}
    llm, _ = make_llm({GROQ: [reply(plan)]})
    result = await plan_question("What was cash at 28 February 2026?", today=TODAY, llm=llm)
    assert result.data.answerable_in_principle


async def test_a_year_after_today_stays_unanswerable():
    llm, _ = make_llm({GROQ: [reply(future_plan(2027))]})
    result = await plan_question("What was the turnover in 2027?", today=TODAY, llm=llm)
    assert not result.data.answerable_in_principle


@pytest.mark.parametrize(
    "question",
    ["What will turnover be in 2026?", "Forecast profit for 2026", "Expected sales 2026"],
)
async def test_a_forecast_for_this_year_stays_unanswerable(question):
    llm, _ = make_llm({GROQ: [reply(future_plan(2026))]})
    result = await plan_question(question, today=TODAY, llm=llm)
    assert not result.data.answerable_in_principle


async def test_other_reasons_for_unanswerable_are_left_alone():
    llm, _ = make_llm({GROQ: [reply(future_plan(2024, "UK accounts are annual, not quarterly."))]})
    result = await plan_question("What was turnover in Q3 2024?", today=TODAY, llm=llm)
    assert not result.data.answerable_in_principle
    assert result.data.unanswerable_reason == "UK accounts are annual, not quarterly."


@pytest.mark.parametrize("question", ["", "   \n ", "x" * (MAX_QUESTION_CHARS + 1)])
async def test_empty_or_oversized_questions_are_refused_before_any_model_call(question):
    llm, provider = make_llm({GROQ: [reply(plan_json())]})
    with pytest.raises(ValueError):
        await plan_question(question, today=TODAY, llm=llm)
    assert provider.calls == []


# -- the labelled questions --------------------------------------------------------------------


def test_the_dataset_has_forty_questions_covering_every_intent_and_the_refusals():
    cases = load_cases()
    assert len(cases) >= 40
    assert len({c.question for c in cases}) == len(cases)
    assert {c.expected["intent"] for c in cases} == {
        "ownership",
        "financial_figure",
        "officers",
        "status_event",
        "address",
        "other",
    }
    assert {c.expected["period"]["kind"] for c in cases} == {
        "none",
        "current",
        "year",
        "range",
        "date",
    }
    assert any(not c.expected["answerable_in_principle"] for c in cases)
    assert {c.expected["metric"] for c in cases if c.expected["metric"]} >= {
        "turnover",
        "profit_before_tax",
        "net_assets",
        "employees",
        "other",
    }


def test_no_labelled_question_is_also_a_worked_example_in_the_prompt():
    # The examples teach the model; a test question appearing there would inflate the score.
    for case in load_cases():
        assert case.question not in planner.SYSTEM_PROMPT


def test_summarise_counts_exact_matches_and_which_fields_missed():
    rows = [
        {"differs": [], "model": GROQ, "tokens": 10, "seconds": 1.0},
        {"differs": ["period"], "model": GROQ, "tokens": 12, "seconds": 3.0},
        {"differs": list(FIELDS), "error": "boom"},
    ]
    summary = summarise(rows)
    assert summary["cases"] == 3 and summary["exact_match"] == 1
    assert summary["field_errors"]["period"] == 2 and summary["field_errors"]["intent"] == 1
    assert summary["errors"] == 1 and summary["tokens"] == 22
    assert summary["models"] == {GROQ: 2, "none": 1}
    assert not summary["passes_plan_threshold"]
