"""The 8.2 metrics: each one scored on small hand-made cases, offline.

A case is a DatasetCase (the label); an `Observed` is what the pipeline did. The tests build both
by hand, so each says exactly which fact makes a metric pass or fail.
"""

import pytest

from corpgraph.evals.metrics import (
    needs_judge,
    passed,
    score_case,
    summarise,
    wilson,
)
from corpgraph.models.answer import Answer, Citation, LLMCall
from corpgraph.models.dataset import DatasetCase
from corpgraph.models.evalrun import (
    CaseResult,
    ExtractedText,
    JudgeVerdict,
    Observed,
    TriageTrail,
)
from corpgraph.models.qa import Period, QuestionPlan

TID = "TID-2012"
OTHER = "TID-2013"

VERIFICATION = {"method": "page_image", "by": "test", "on": "2026-11-23"}


def make_case(**overrides) -> DatasetCase:
    base = {
        "id": "case-1",
        "company_number": "03781700",
        "company_name": "ACME LIMITED",
        "question": "What was the turnover in 2012?",
        "type": "financial_figure",
        "expected_status": "answered",
        "expected_method": "pdf",
        "expected_answer": "Turnover was 140,578 (thousand pounds).",
        "expected_values": ["140,578"],
        "evidence": [
            {
                "kind": "filing_page",
                "transaction_id": TID,
                "made_up_date": "2012-12-31",
                "page": 13,
                "quote": "Turnover 140,578",
            }
        ],
        "verification": VERIFICATION,
        "split": "test",
    }
    base.update(overrides)
    return DatasetCase.model_validate(base)


def make_plan(**overrides) -> QuestionPlan:
    base = {
        "intent": "financial_figure",
        "period": Period(kind="year", year=2012, end_year=None, as_of=None),
        "metric": "turnover",
        "ownership_focus": None,
        "answerable_in_principle": True,
        "unanswerable_reason": None,
    }
    base.update(overrides)
    return QuestionPlan(**base)


def page_citation(tid: str = TID, page: int = 13, verified: bool = True) -> Citation:
    return Citation(
        source_id="s1",
        kind="page",
        label=f"Accounts, page {page}",
        transaction_id=tid,
        page=page,
        quote="Turnover 140,578",
        verified=verified,
    )


def make_answer(status="answered", text="Turnover was £140,578k.", **overrides) -> Answer:
    base = {
        "status": status,
        "text": text,
        "plan": make_plan(),
        "method": "pdf",
        "citations": [page_citation()],
    }
    base.update(overrides)
    return Answer(**base)


def lost(**overrides) -> Answer:
    """An answer that is wrong and cites nothing, so the question fails and a stage is blamed."""
    return make_answer(text="Not it.", citations=[], **overrides)


def good_observed(**overrides) -> Observed:
    base = {
        "answer": make_answer(),
        "route": "filings",
        "selected": [TID, OTHER],
        "triage": [
            TriageTrail(transaction_id=TID, strategy="outline", pages=[12, 13, 14], ranked=[13, 12])
        ],
        "extracted": [ExtractedText(transaction_id=TID, page=13, text="| Turnover | 140,578 |")],
        "seconds": 20.0,
    }
    base.update(overrides)
    return Observed(**base)


# -- a clean pass ----------------------------------------------------------------------------------


def test_every_stage_passes_on_a_good_trail():
    score = score_case(make_case(), good_observed())
    for name in (
        "planner_intent",
        "planner_answerable",
        "planner_period",
        "route",
        "selection",
        "selection_top1",
        "page_recall",
        "page_ranked_first",
        "extraction",
        "status",
        "values",
        "correct",
        "citation",
        "false_refusal",
    ):
        check = getattr(score, name)
        assert check.applies and check.ok, name
    assert not score.refusal.applies
    assert passed(score)
    assert score.failure_stage is None


# -- planner ---------------------------------------------------------------------------------------


def test_planner_intent_follows_the_question_type():
    wrong = good_observed(
        answer=make_answer(plan=make_plan(intent="ownership", metric=None), text="Not it.")
    )
    assert score_case(make_case(), wrong).planner_intent.ok is False
    assert score_case(make_case(), wrong).failure_stage == "planner"
    # A wrong intent that still ends in the right answer is a planner miss, not a failed question.
    lucky = good_observed(answer=make_answer(plan=make_plan(intent="ownership", metric=None)))
    lucky_score = score_case(make_case(), lucky)
    assert lucky_score.planner_intent.ok is False and passed(lucky_score)
    assert lucky_score.failure_stage is None


def test_planner_period_needs_the_year_the_question_names():
    wrong_year = make_plan(period=Period(kind="year", year=2013, end_year=None, as_of=None))
    score = score_case(make_case(), good_observed(answer=make_answer(plan=wrong_year)))
    assert score.planner_period.ok is False


def test_planner_period_accepts_a_date_in_that_year():
    on_date = Period(kind="date", year=None, end_year=None, as_of="2012-06-30")
    score = score_case(
        make_case(), good_observed(answer=make_answer(plan=make_plan(period=on_date)))
    )
    assert score.planner_period.ok


def test_planner_period_current_for_now_and_unscored_when_no_period_is_named():
    now = make_case(
        question="Who is the immediate parent company now?",
        type="current_ownership",
        expected_method="register",
        evidence=[
            {"kind": "register", "source": "pscs", "register_snapshot": "2026-11-23"},
        ],
        verification={"method": "register", "by": "t", "on": "2026-11-23"},
    )
    plan = make_plan(
        intent="ownership",
        metric=None,
        ownership_focus="immediate_parent",
        period=Period(kind="none", year=None, end_year=None, as_of=None),
    )
    score = score_case(now, Observed(answer=make_answer(plan=plan), route="psc_register"))
    assert score.planner_period.ok is False  # "now" means current, not none

    undated = make_case(question="When was the company incorporated?", type="status_event")
    assert not score_case(undated, good_observed()).planner_period.applies


def test_planner_answerable_only_where_the_label_fixes_it():
    quarterly = make_case(
        question="What was the turnover in the third quarter of 2013?",
        type="unanswerable",
        unanswerable_kind="quarterly",
        expected_status="not_answerable",
        expected_method=None,
        expected_values=[],
        evidence=[],
        verification={"method": "by_definition", "by": "t", "on": "2026-11-23"},
    )
    said_yes = Observed(answer=make_answer(status="not_found"), route="filings")
    assert score_case(quarterly, said_yes).planner_answerable.ok is False

    refused = quarterly.model_copy(update={"expected_status": "refused"})
    assert not score_case(refused, said_yes).planner_answerable.applies


# -- route -----------------------------------------------------------------------------------------


def test_route_family_depends_on_where_the_label_says_the_answer_is():
    assert score_case(make_case(), good_observed(route="officers")).route.ok is False
    assert score_case(make_case(), good_observed(route=None)).route.ok is False

    register = make_case(
        question="Who is the immediate parent company now?",
        type="current_ownership",
        expected_method="register",
        evidence=[{"kind": "register", "source": "pscs", "register_snapshot": "2026-11-23"}],
        verification={"method": "register", "by": "t", "on": "2026-11-23"},
    )
    assert score_case(register, good_observed(route="psc_register")).route.ok
    assert score_case(register, good_observed(route="filings")).route.ok is False


def test_a_refusal_may_stop_at_the_planner_or_the_router():
    case = make_case(
        question="What will the turnover be in 2030?",
        type="unanswerable",
        unanswerable_kind="future",
        expected_status="not_answerable",
        expected_method=None,
        expected_values=[],
        evidence=[],
        verification={"method": "by_definition", "by": "t", "on": "2026-11-23"},
    )
    stopped = Observed(answer=make_answer(status="not_answerable"), route=None)
    assert score_case(case, stopped).route.ok
    assert score_case(case, Observed(answer=make_answer(), route="filings")).route.ok is False


# -- selection and pages -------------------------------------------------------------------------


def test_selection_is_recall_and_top1_is_the_first_choice():
    second = good_observed(selected=[OTHER, TID])
    score = score_case(make_case(), second)
    assert score.selection.ok and score.selection_top1.ok is False
    none = score_case(make_case(), good_observed(selected=[OTHER], answer=lost()))
    assert none.selection.ok is False
    assert none.failure_stage == "selection"
    # Right answer from a different filing (a comparative column): the stage metric still misses.
    lucky = score_case(make_case(), good_observed(selected=[OTHER]))
    assert lucky.selection.ok is False and lucky.failure_stage is None


def test_page_recall_needs_a_labelled_page_among_those_sent_to_extraction():
    off = good_observed(
        answer=lost(),
        triage=[TriageTrail(transaction_id=TID, pages=[20, 21], ranked=[20])],
        extracted=[ExtractedText(transaction_id=TID, page=20, text="elsewhere")],
    )
    score = score_case(make_case(), off)
    assert score.page_recall.ok is False
    assert score.page_ranked_first.ok is False
    assert score.failure_stage == "page_selection"
    # Extraction is only scored on a page that was read.
    assert not score.extraction.applies


def test_page_recall_misses_when_the_labelled_filing_was_never_triaged():
    other = good_observed(triage=[TriageTrail(transaction_id=OTHER, pages=[13], ranked=[13])])
    score = score_case(make_case(), other)
    assert score.page_recall.ok is False
    assert "not triaged" in score.page_recall.detail


def test_ranked_first_is_stricter_than_recall():
    second = good_observed(
        triage=[TriageTrail(transaction_id=TID, pages=[12, 13], ranked=[12, 13])]
    )
    score = score_case(make_case(), second)
    assert score.page_recall.ok and score.page_ranked_first.ok is False


def test_extraction_checks_the_text_of_the_labelled_page():
    garbled = good_observed(
        answer=lost(),
        extracted=[ExtractedText(transaction_id=TID, page=13, text="| Turnover | 140,S78 |")],
    )
    score = score_case(make_case(), garbled)
    assert score.extraction.ok is False
    assert score.failure_stage == "extraction"


def test_page_metrics_do_not_apply_to_register_or_ixbrl_answers():
    ixbrl = make_case(
        expected_method="ixbrl",
        evidence=[{"kind": "ixbrl", "transaction_id": TID, "made_up_date": "2024-12-31"}],
        verification={"method": "filing_text", "by": "t", "on": "2026-11-23"},
    )
    score = score_case(ixbrl, good_observed())
    assert not score.page_recall.applies and not score.extraction.applies
    assert score.selection.applies


# -- the answer ------------------------------------------------------------------------------------


def test_values_ignore_punctuation_and_case():
    case = make_case(expected_values=["Fidessa group plc"], question="Who was the owner in 2012?")
    obs = good_observed(answer=make_answer(text="The parent was FIDESSA GROUP PLC."))
    assert score_case(case, obs).values.ok


def test_a_missing_value_fails_unless_the_judge_agrees():
    obs = good_observed(answer=make_answer(text="Turnover was about 140 million."))
    case = make_case()
    assert needs_judge(case, obs)
    assert score_case(case, obs).correct.ok is False
    assert score_case(case, obs).failure_stage == "answer"

    agreed = score_case(case, obs, judge=JudgeVerdict(correct=True, reason="same figure"))
    assert agreed.correct.ok and agreed.values.ok is False
    refused = score_case(case, obs, judge=JudgeVerdict(correct=False, reason="different"))
    assert refused.correct.ok is False


def test_the_judge_cannot_rescue_a_wrong_verdict():
    obs = good_observed(answer=make_answer(status="not_found", text="I could not find it."))
    assert not needs_judge(make_case(), obs)
    score = score_case(make_case(), obs, judge=JudgeVerdict(correct=True))
    assert score.correct.ok is False and score.status.ok is False


def test_citation_must_name_the_right_filing_and_page():
    wrong_page = good_observed(answer=make_answer(citations=[page_citation(page=40)]))
    assert score_case(make_case(), wrong_page).citation.ok is False

    wrong_filing = good_observed(answer=make_answer(citations=[page_citation(tid=OTHER)]))
    assert score_case(make_case(), wrong_filing).citation.ok is False

    unverified = good_observed(answer=make_answer(citations=[page_citation(verified=False)]))
    assert score_case(make_case(), unverified).citation.ok is False

    right_number_wrong_place = score_case(make_case(), wrong_page)
    assert right_number_wrong_place.correct.ok and not passed(right_number_wrong_place)
    assert right_number_wrong_place.failure_stage == "citation"


def test_an_ixbrl_citation_of_the_right_filing_counts():
    tags = Citation(
        source_id="s1", kind="ixbrl", label="Accounts tags", transaction_id=TID, verified=True
    )
    obs = good_observed(answer=make_answer(citations=[tags], method="ixbrl"))
    assert score_case(make_case(), obs).citation.ok


def test_a_register_answer_needs_a_register_citation():
    case = make_case(
        question="Who is the immediate parent company now?",
        type="current_ownership",
        expected_method="register",
        evidence=[{"kind": "register", "source": "pscs", "register_snapshot": "2026-11-23"}],
        verification={"method": "register", "by": "t", "on": "2026-11-23"},
    )
    cited = Citation(source_id="r1", kind="register", label="PSC register", verified=True)
    assert score_case(case, good_observed(answer=make_answer(citations=[cited]))).citation.ok
    assert score_case(case, good_observed(answer=make_answer(citations=[]))).citation.ok is False


# -- refusals --------------------------------------------------------------------------------------


def refusal_case() -> DatasetCase:
    return make_case(
        question="What was the turnover in the third quarter of 2013?",
        type="unanswerable",
        unanswerable_kind="quarterly",
        expected_status="not_answerable",
        expected_method=None,
        expected_values=[],
        evidence=[],
        verification={"method": "by_definition", "by": "t", "on": "2026-11-23"},
    )


def test_a_correct_refusal_scores_and_an_invented_answer_does_not():
    good = Observed(answer=make_answer(status="not_answerable", text="Quarterly: no."))
    score = score_case(refusal_case(), good)
    assert score.refusal.ok and passed(score) and not score.citation.applies

    invented = Observed(answer=make_answer(status="answered"), route="filings")
    bad = score_case(refusal_case(), invented)
    assert bad.refusal.ok is False and not passed(bad)


def test_wrongly_declining_an_answerable_question_is_a_false_refusal():
    obs = good_observed(answer=make_answer(status="not_answerable", text="No."))
    score = score_case(make_case(), obs)
    assert score.false_refusal.ok is False
    # not_found is a miss, but it is not a refusal
    nothing = good_observed(answer=make_answer(status="not_found", text="Not found."))
    assert score_case(make_case(), nothing).false_refusal.ok


# -- failures and summary -------------------------------------------------------------------


def test_an_error_counts_against_the_end_to_end_score_only():
    score = score_case(make_case(), Observed(error="LLMError: all models failed"))
    assert score.correct.ok is False and score.failure_stage == "error"
    assert not score.planner_intent.applies and not score.route.applies
    assert not score.selection.applies and not score.page_recall.applies


def test_the_earliest_failing_stage_is_the_one_reported():
    obs = good_observed(
        answer=make_answer(plan=make_plan(intent="ownership", metric=None), text="Not it."),
        selected=[OTHER],
    )
    assert score_case(make_case(), obs).failure_stage == "planner"


def test_wilson_interval_is_wide_for_few_cases():
    low, high = wilson(5, 5)
    assert low < 0.6 and high == 1.0
    assert wilson(0, 0) == (0.0, 0.0)
    low, high = wilson(50, 100)
    assert 0.39 < low < 0.41 and 0.59 < high < 0.61


def result_for(case: DatasetCase, observed: Observed, judge=None) -> CaseResult:
    return CaseResult(
        id=case.id,
        split=case.split,
        type=case.type,
        company_number=case.company_number,
        question=case.question,
        expected_status=case.expected_status,
        expected_method=case.expected_method,
        expected_answer=case.expected_answer,
        observed=observed,
        score=score_case(case, observed, judge=judge),
    )


def test_summary_counts_rates_stages_latency_and_tokens():
    call = LLMCall(
        step="plan",
        alias="fast",
        model="m",
        prompt_tokens=100,
        completion_tokens=20,
        cost_usd=None,
        seconds=1.0,
    )
    ok = result_for(
        make_case(id="a"),
        good_observed(answer=make_answer(llm_calls=[call], timings={"plan": 1.0}), seconds=10),
    )
    miss = result_for(make_case(id="b"), good_observed(selected=[OTHER], answer=lost(), seconds=30))
    invented = result_for(
        refusal_case().model_copy(update={"id": "c"}),
        Observed(answer=make_answer(status="answered"), route="filings", seconds=5),
    )
    broken = result_for(make_case(id="d"), Observed(error="boom", seconds=1))

    summary = summarise([ok, miss, invented, broken])

    assert summary["cases"] == 4 and summary["passed"] == 1 and summary["errors"] == 1
    assert summary["metrics"]["selection"] == {
        "n": 2,
        "hits": 1,
        "rate": 0.5,
        "ci95": summary["metrics"]["selection"]["ci95"],
    }
    assert summary["metrics"]["correct"]["n"] == 4
    assert summary["failure_stages"] == {"error": 1, "planner": 1, "selection": 1}
    assert summary["hallucinated"] == 1
    assert summary["by_type"]["financial_figure"] == {"n": 3, "passed": 1}
    assert summary["latency_seconds"]["max"] == 30
    assert summary["llm"]["prompt_tokens"] == 100 and summary["llm"]["cost_usd"] is None
    assert summary["llm"]["priced_calls"] == 0


@pytest.mark.parametrize("metric", ["selection", "page_recall", "citation"])
def test_a_metric_with_no_applicable_case_has_no_rate(metric):
    register_only = result_for(
        make_case(
            question="Who is the immediate parent company now?",
            type="current_ownership",
            expected_method="register",
            evidence=[{"kind": "register", "source": "pscs", "register_snapshot": "2026-11-23"}],
            verification={"method": "register", "by": "t", "on": "2026-11-23"},
        ),
        good_observed(route="psc_register", answer=make_answer(citations=[])),
    )
    rate = summarise([register_only])["metrics"][metric]
    if metric == "citation":
        assert rate["n"] == 1 and rate["hits"] == 0
    else:
        assert rate["n"] == 0 and rate["rate"] is None


# -- what counts as the answer, and what counts as a decline ---------------------------------------


def test_names_in_the_evidence_lines_are_part_of_the_answer():
    case = make_case(
        expected_values=["Armour", "Broadbent"], question="Who were the directors in 2012?"
    )
    obs = good_observed(
        answer=make_answer(
            text="12 officers in office.", facts=["Armour, J (director)", "Broadbent, P (director)"]
        )
    )
    assert score_case(case, obs).values.ok
    assert not needs_judge(case, obs)
    bare = good_observed(answer=make_answer(text="12 officers in office."))
    assert score_case(case, bare).values.ok is False


def test_either_decline_is_right_end_to_end_but_only_the_exact_one_is_a_refusal_hit():
    person = refusal_case().model_copy(
        update={"expected_status": "refused", "unanswerable_kind": "person_centric"}
    )
    by_planner = Observed(answer=make_answer(status="not_answerable", text="No."))
    score = score_case(person, by_planner)
    assert score.correct.ok and passed(score)
    assert score.status.ok is False and score.refusal.ok is False

    # A decline does not excuse a question that should have been answered, or an invented answer.
    assert score_case(make_case(), by_planner).correct.ok is False
    assert score_case(person, good_observed()).correct.ok is False
    # not_found is not a decline.
    nothing = Observed(answer=make_answer(status="not_found", text="Nothing."))
    assert score_case(person, nothing).correct.ok is False
