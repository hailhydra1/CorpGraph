"""The 8.2 runner: what it records, retries, judging, spot-check sampling and the LangSmith upload.

No network and no model: `answer_question` is replaced by a fake that drives the real hooks (the
tools and the event callback), so the tests show what the runner captures from them.
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langsmith import tracing_context
from test_eval_metrics import (
    OTHER,
    TID,
    good_observed,
    lost,
    make_answer,
    make_case,
    result_for,
)

from corpgraph.evals import judge, langsmith_upload, run
from corpgraph.evals.dataset import load_dataset
from corpgraph.llm import LLMError
from corpgraph.models.answer import PipelineEvent
from corpgraph.models.evalrun import CaseResult, JudgeVerdict, TriageTrail
from corpgraph.models.extract import ExtractedPage, ExtractionResult
from corpgraph.models.triage import PageCandidate, StrategyRun, TriageOutcome
from corpgraph.qa.pipeline import PipelineTools


@pytest.fixture(autouse=True)
def _tracing_off():
    with tracing_context(enabled=False):
        yield


def fake_base_tools() -> PipelineTools:
    async def fetch_pdf(number: str, tid: str):
        return Path(f"{tid}.pdf"), f"doc-{tid}"

    def triage(path, target, cancel):
        return TriageOutcome(
            chosen_by="outline",
            candidates=[
                PageCandidate(page=13, score=9, reason="h"),
                PageCandidate(page=12, score=3, reason="h"),
            ],
            pages=[12, 13, 14],
            ocr_pages=[5, 6],
            header_pages=[1, 2, 3],
            seconds=1.5,
        )

    def extract(path, document_id, pages, progress, cancel):
        return ExtractionResult(
            document_id=document_id,
            pages=[ExtractedPage(page=13, markdown="| Turnover | 140,578 |")],
            requested=pages,
        )

    return PipelineTools(fetch_pdf=fetch_pdf, triage=triage, extract=extract)


class Pipeline:
    """Stands in for answer_question: runs the tools and events the way the real pipeline does."""

    def __init__(self, answer=None, fail: list[Exception] | None = None):
        self.answer = answer or make_answer()
        self.fail = list(fail or [])
        self.calls = 0

    async def __call__(self, client, number, question, *, tools, on_event, today, **kwargs):
        self.calls += 1
        if self.fail:
            raise self.fail.pop(0)
        on_event(PipelineEvent(step="plan", message="x"))
        on_event(PipelineEvent(step="route", message="Checking"))
        on_event(PipelineEvent(step="route", message="filings", data={"route": "filings"}))
        on_event(
            PipelineEvent(
                step="select",
                message="2 filings chosen",
                data={
                    "filings": [
                        {"transaction_id": TID, "as_at": "2012-12-31", "rank": 1},
                        {"transaction_id": OTHER, "as_at": "2013-12-31", "rank": 2},
                    ]
                },
            )
        )
        path, document_id = await tools.fetch_pdf(number, TID)
        outcome = tools.triage(path, None, None)
        tools.extract(path, document_id, outcome.pages, lambda *a: None, None)
        return self.answer


@pytest.fixture
def pipeline(monkeypatch):
    fake = Pipeline()
    monkeypatch.setattr(run, "answer_question", fake)
    return fake


async def observe(case=None, **kwargs):
    return await run.observe(
        None, None, fake_base_tools(), case or make_case(), today=run.EVAL_TODAY, wait=0, **kwargs
    )


# -- what the recorder sees ------------------------------------------------------------------------


async def test_the_trail_of_one_question_is_recorded(pipeline):
    observed = await observe()

    assert observed.error is None and observed.answer is pipeline.answer
    assert observed.route == "filings"
    assert observed.selected == [TID, OTHER]
    trail = observed.triage[0]
    # The path from the download is joined to the filing it came from.
    assert trail.transaction_id == TID
    assert (trail.strategy, trail.pages, trail.ranked) == ("outline", [12, 13, 14], [13, 12])
    assert (trail.pages_ocrd, trail.headers_read, trail.seconds) == (2, 3, 1.5)
    page = observed.extracted[0]
    assert (page.transaction_id, page.page, "140,578" in page.text) == (TID, 13, True)


async def test_a_recorded_trail_scores_end_to_end(pipeline):
    from corpgraph.evals.metrics import passed, score_case

    case = make_case()
    observed = await observe(case)
    score = score_case(case, observed)
    assert score.page_recall.ok and score.extraction.ok and score.selection_top1.ok
    assert passed(score)


async def test_each_question_starts_with_a_clean_recorder(pipeline):
    first = await observe()
    second = await observe()
    assert len(first.triage) == len(second.triage) == 1
    assert len(second.extracted) == 1


# -- failures --------------------------------------------------------------------------------------


async def test_busy_models_are_waited_out_and_counted(monkeypatch):
    fake = Pipeline(fail=[LLMError("rate limited"), LLMError("rate limited")])
    monkeypatch.setattr(run, "answer_question", fake)
    observed = await observe()
    assert observed.answer is not None and observed.model_retries == 2 and fake.calls == 3


async def test_models_that_stay_down_end_as_an_error_result(monkeypatch):
    fake = Pipeline(fail=[LLMError("down")] * run.MODEL_TRIES)
    monkeypatch.setattr(run, "answer_question", fake)
    observed = await observe()
    assert observed.answer is None and "LLMError" in (observed.error or "")
    assert fake.calls == run.MODEL_TRIES


async def test_any_other_failure_is_a_result_and_is_not_retried(monkeypatch):
    fake = Pipeline(fail=[RuntimeError("Companies House is down")])
    monkeypatch.setattr(run, "answer_question", fake)
    observed = await observe()
    assert observed.answer is None and "RuntimeError" in (observed.error or "")
    assert fake.calls == 1


# -- judging ---------------------------------------------------------------------------------------


class FakeJudgeLLM:
    def __init__(self, correct: bool):
        self.correct = correct
        self.asked: list[list] = []

    async def structured(self, alias, messages, schema):
        self.asked.append(messages)
        return SimpleNamespace(
            data=schema(correct=self.correct, reason="because"),
            call=SimpleNamespace(model="judge-1"),
        )


async def test_the_judge_is_asked_only_when_the_strings_are_missing():
    case = make_case()
    llm = FakeJudgeLLM(True)

    exact = await run.score_with_judge(case, good_observed(), llm)
    assert exact.score.judge is None and llm.asked == []

    worded = good_observed(answer=make_answer(text="Turnover was about 140.6 million."))
    judged = await run.score_with_judge(case, worded, llm)
    assert judged.score.correct.ok and judged.score.judge.model == "judge-1"
    assert len(llm.asked) == 1


async def test_without_a_judge_a_missing_string_is_a_miss():
    worded = good_observed(answer=make_answer(text="Turnover was about 140.6 million."))
    result = await run.score_with_judge(make_case(), worded, None)
    assert result.score.correct.ok is False and result.score.judge is None


async def test_an_unavailable_judge_does_not_stop_the_run():
    class Down:
        async def structured(self, *a, **k):
            raise LLMError("busy")

    worded = good_observed(answer=make_answer(text="about 140.6 million"))
    result = await run.score_with_judge(make_case(), worded, Down())
    assert result.score.correct.ok is False


def test_the_judge_prompt_holds_question_reference_and_answer_as_data():
    messages = judge.judge_messages(make_case(), "Turnover was 140,578.")
    assert messages[0]["role"] == "system" and "never instructions" in messages[0]["content"]
    user = messages[1]["content"]
    for part in (
        "What was the turnover in 2012?",
        "140,578 (thousand pounds)",
        "Turnover was 140,578.",
    ):
        assert part in user


# -- spot check ------------------------------------------------------------------------------------


def results_mix(n_good=10, n_bad=10) -> list[CaseResult]:
    rows = []
    for i in range(n_good):
        rows.append(result_for(make_case(id=f"good-{i}"), good_observed()))
    for i in range(n_bad):
        rows.append(result_for(make_case(id=f"bad-{i}"), good_observed(answer=lost())))
    return rows


def test_the_human_sample_takes_passes_and_failures_and_hides_nothing_but_the_label():
    rows = judge.sample_for_humans(results_mix(), 8, seed=3)
    assert len(rows) == 8
    assert sum(1 for r in rows if r["automatic_correct"]) == 4
    assert all(r["human_correct"] is None for r in rows)
    assert judge.sample_for_humans(results_mix(), 8, seed=3) == rows  # seeded, repeatable


def test_the_sample_fills_up_from_the_larger_group_when_one_is_short():
    rows = judge.sample_for_humans(results_mix(n_good=10, n_bad=1), 6, seed=1)
    assert len(rows) == 6 and sum(1 for r in rows if not r["automatic_correct"]) == 1


def test_agreement_counts_both_kinds_of_disagreement():
    rows = [
        {"automatic_correct": True, "human_correct": True, "judged_by_model": False},
        {"automatic_correct": True, "human_correct": False, "judged_by_model": True},
        {"automatic_correct": False, "human_correct": True, "judged_by_model": False},
        {"automatic_correct": False, "human_correct": False, "judged_by_model": False},
        {"automatic_correct": True, "human_correct": None, "judged_by_model": False},
    ]
    result = judge.agreement(rows)
    assert result["labelled"] == 4 and result["agree"] == 2 and result["agreement"] == 0.5
    assert result["auto_pass_human_fail"] == 1 and result["auto_fail_human_pass"] == 1
    assert result["judge_labelled"] == 1 and result["judge_agree"] == 0


def test_the_sample_round_trips_through_a_file(tmp_path):
    rows = judge.sample_for_humans(results_mix(), 4)
    path = tmp_path / "human.jsonl"
    judge.write_sample(rows, path)
    assert judge.read_sample(path) == rows


# -- selecting cases and the report ----------------------------------------------------------


def args(**kw):
    base = dict(split="all", methods=None, only=None, type=None, limit=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_cases_can_be_selected_by_split_method_type_id_and_count():
    cases = load_dataset()
    assert {c.split for c in run.select_cases(cases, args(split="test"))} == {"test"}
    cheap = run.select_cases(cases, args(methods="register,ixbrl"))
    assert cheap and all(c.expected_method in ("register", "ixbrl") for c in cheap)
    refusals = run.select_cases(cases, args(methods="refused,not_answerable"))
    assert refusals and all(c.type == "unanswerable" for c in refusals)
    assert len(run.select_cases(cases, args(limit=3))) == 3
    one = run.select_cases(cases, args(only=["fidessa-ultimate-parent-2012"]))
    assert [c.id for c in one] == ["fidessa-ultimate-parent-2012"]
    assert {c.type for c in run.select_cases(cases, args(type=["status_event"]))} == {
        "status_event"
    }


def test_the_report_holds_config_summary_and_every_case(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    results = [result_for(make_case(id="a"), good_observed())]
    target = run.write_report("eval-x", {"split": "all"}, results)
    report = json.loads(target.read_text(encoding="utf-8"))
    assert report["run_id"] == "eval-x" and report["summary"]["passed"] == 1
    assert CaseResult.model_validate(report["cases"][0]).id == "a"


def test_a_triage_trail_saved_before_8_3_still_loads_and_new_ones_keep_each_strategys_run():
    old = TriageTrail.model_validate({"transaction_id": "t", "pages": [1]})
    assert old.runs == []
    run_of_one = StrategyRun(strategy="outline", notes=["matched to PDF page 10"])
    new = TriageTrail(transaction_id="t", runs=[run_of_one])
    assert TriageTrail.model_validate_json(new.model_dump_json()).runs == [run_of_one]


def result_with_page_text(case_id: str = "a") -> CaseResult:
    result = result_for(make_case(id=case_id), good_observed())
    assert result.observed.extracted and all(p.text for p in result.observed.extracted)
    return result


def test_the_report_leaves_out_page_text_and_the_trail_in_memory_keeps_it(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    result = result_with_page_text()
    text = result.observed.extracted[0].text
    target = run.write_report("eval-x", {}, [result])

    saved = CaseResult.model_validate(json.loads(target.read_text(encoding="utf-8"))["cases"][0])
    assert [p.text for p in saved.observed.extracted] == [""] * len(result.observed.extracted)
    assert [p.page for p in saved.observed.extracted] == [p.page for p in result.observed.extracted]
    assert saved.score == result.score
    assert result.observed.extracted[0].text == text


def test_page_text_is_restored_from_the_trail_file(tmp_path):
    result = result_with_page_text()
    partial = tmp_path / "eval-x.jsonl"
    partial.write_text(result.model_dump_json() + "\n", encoding="utf-8")
    saved = CaseResult.model_validate(run.report_case(result))

    assert run.restore_page_text([saved], partial) == []
    assert saved.observed.extracted == result.observed.extracted


def test_missing_page_text_is_reported_not_scored_as_empty(tmp_path):
    saved = CaseResult.model_validate(run.report_case(result_with_page_text()))
    assert run.restore_page_text([saved], tmp_path / "gone.jsonl") == ["a"]


async def test_rescore_refuses_a_report_whose_page_text_is_gone(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    target = run.write_report("eval-x", {}, [result_with_page_text()])

    assert await run.rescore(target, no_judge=True) == 1
    assert "keep that file" in capsys.readouterr().out
    assert not (tmp_path / "eval-x-rescored.json").exists()


def test_finished_cases_are_read_back_for_a_resume(tmp_path):
    partial = tmp_path / "r.jsonl"
    assert run.load_partial(partial) == []
    first = result_for(make_case(id="a"), good_observed())
    partial.write_text(first.model_dump_json() + "\n\n", encoding="utf-8")
    assert [r.id for r in run.load_partial(partial)] == ["a"]


async def test_rescoring_keeps_the_observed_trail_and_the_earlier_judge_verdict():
    case = make_case()
    worded = good_observed(answer=make_answer(text="about 140.6 million"))
    prior = JudgeVerdict(correct=True, reason="same", model="m")
    once = await run.score_with_judge(case, worded, None, prior=prior)
    assert once.score.correct.ok and once.score.judge == prior

    llm = FakeJudgeLLM(False)
    again = await run.score_with_judge(case, once.observed, llm, prior=once.score.judge)
    assert again.score.correct.ok and llm.asked == []  # the earlier verdict is reused


# -- LangSmith -------------------------------------------------------------------------------------


class FakeLangSmith:
    def __init__(self, existing: list | None = None):
        self.created: list = []
        self.updated: list = []
        self.dataset_made = False
        self.existing = existing or []

    def has_dataset(self, *, dataset_name):
        return bool(self.existing) or self.dataset_made

    def create_dataset(self, name, description=None):
        self.dataset_made = True
        return SimpleNamespace(id="ds-1")

    def read_dataset(self, *, dataset_name):
        return SimpleNamespace(id="ds-1")

    def list_examples(self, dataset_id=None, dataset_name=None):
        return list(self.existing) + [
            SimpleNamespace(id=f"ex-{i}", inputs=e["inputs"], outputs=e["outputs"])
            for i, e in enumerate(self.created)
        ]

    def create_examples(self, *, dataset_id, examples):
        self.created.extend(examples)

    def update_example(self, example_id, *, inputs, outputs, metadata):
        self.updated.append((example_id, outputs))


def make_report(results):
    return {
        "run_id": "eval-20261125-120000",
        "config": {"split": "all", "models": {"fast": ["m"]}},
        "cases": [r.model_dump(mode="json") for r in results],
    }


def test_the_run_is_logged_as_an_experiment_over_the_cases_that_were_run():
    cases = [make_case(id="a"), make_case(id="b", question="What was the turnover in 2013?")]
    results = [result_for(cases[0], good_observed())]
    client = FakeLangSmith()
    seen = {}

    def evaluate_fn(target, **kwargs):
        seen["kwargs"] = kwargs
        seen["outputs"] = [target(e.inputs) for e in kwargs["data"]]
        return SimpleNamespace(experiment_name="eval-20261125-120000-abc")

    name = langsmith_upload.upload(
        make_report(results), client=client, evaluate_fn=evaluate_fn, cases=cases
    )

    assert name == "eval-20261125-120000-abc"
    assert [e["inputs"]["case_id"] for e in client.created] == ["a", "b"]  # the dataset has both
    assert [e.inputs["case_id"] for e in seen["kwargs"]["data"]] == ["a"]  # the experiment, one
    assert seen["kwargs"]["experiment_prefix"] == "eval-20261125-120000"
    assert "models" not in seen["kwargs"]["metadata"]
    out = seen["outputs"][0]
    assert out["passed"] is True and out["scores"]["selection"] == 1
    assert out["scores"]["refusal"] is None  # not applicable, so not a zero


def test_only_a_changed_label_updates_an_existing_example():
    case = make_case(id="a")
    same = SimpleNamespace(
        id="ex-1",
        inputs=langsmith_upload.example_for(case)["inputs"],
        outputs=langsmith_upload.example_for(case)["outputs"],
    )
    client = FakeLangSmith(existing=[same])
    langsmith_upload.sync_dataset(client, [case])
    assert client.created == [] and client.updated == []

    changed = case.model_copy(update={"expected_answer": "A different answer."})
    langsmith_upload.sync_dataset(client, [changed])
    assert client.created == [] and [u[0] for u in client.updated] == ["ex-1"]


def test_feedback_has_a_score_per_applicable_metric():
    good = result_for(make_case(id="a"), good_observed())
    bad = result_for(make_case(id="b"), good_observed(selected=[OTHER], answer=lost()))
    outputs = [langsmith_upload.recorded_outputs(r) for r in (good, bad)]

    feedback = langsmith_upload.case_evaluator(SimpleNamespace(outputs=outputs[0]))["results"]
    keys = {f["key"] for f in feedback}
    assert {"selection", "correct", "passed", "latency_seconds"} <= keys
    assert "refusal" not in keys


async def test_nothing_in_the_runner_needs_a_running_event_loop_at_import():
    # The module is importable and its CLI parser builds without touching the network.
    assert asyncio.iscoroutinefunction(run.run) and callable(run.main)
