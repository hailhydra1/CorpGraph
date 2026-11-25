"""Log a finished eval run as a LangSmith experiment (8.2).

The pipeline was already run and scored by `corpgraph.evals.run`; this does not run it again. It
mirrors the dataset into a LangSmith dataset (one example per labelled question), then calls
LangSmith's `evaluate` with a target that simply hands back each case's recorded outputs. The
experiment then shows, per question, the answer and one feedback score per applicable metric;
LangSmith averages each over the cases it applies to. The LLM calls of the run itself are in the
`corpgraph` tracing project, grouped under one `eval-case` run per question.

Needs `CORPGRAPH_LANGSMITH_API_KEY` (and the endpoint of the account's region).
"""

from collections.abc import Callable
from typing import Any

from corpgraph.evals.dataset import load_dataset
from corpgraph.evals.metrics import METRICS
from corpgraph.models.dataset import DatasetCase
from corpgraph.models.evalrun import CaseResult

DATASET_NAME = "corpgraph-eval"
DESCRIPTION = (
    "Labelled questions about UK companies (corpgraph/evals/dataset.jsonl): the answer, and the "
    "filing and page that hold it. Labels were read off page images by a model; see EVALS.md."
)


def example_for(case: DatasetCase) -> dict[str, Any]:
    return {
        "inputs": {
            "case_id": case.id,
            "company_number": case.company_number,
            "question": case.question,
        },
        "outputs": {
            "expected_status": case.expected_status,
            "expected_method": case.expected_method,
            "expected_answer": case.expected_answer,
            "expected_values": case.expected_values,
        },
        "metadata": {
            "type": case.type,
            "split": case.split,
            "company": case.company_name,
            "verification": case.verification.method,
            "human_spot_checked": case.verification.human_spot_checked,
        },
    }


def recorded_outputs(result: CaseResult) -> dict[str, Any]:
    """What the target returns for a case: the answer and every score, as plain JSON."""
    answer = result.observed.answer
    return {
        "status": answer.status if answer else "error",
        "answer": answer.text if answer else result.observed.error,
        "method": answer.method if answer else None,
        "route": result.observed.route,
        "citations": [c.label for c in answer.citations] if answer else [],
        "passed": bool(result.score.correct.ok)
        and (not result.score.citation.applies or bool(result.score.citation.ok)),
        "failure_stage": result.score.failure_stage,
        "seconds": result.observed.seconds,
        "scores": {
            m: (
                None
                if not getattr(result.score, m).applies
                else int(bool(getattr(result.score, m).ok))
            )
            for m in METRICS
        },
    }


def case_evaluator(run: Any, example: Any = None) -> dict[str, Any]:
    """One feedback score per applicable metric, plus pass/fail and latency."""
    outputs = run.outputs or {}
    results = [
        {"key": name, "score": score}
        for name, score in (outputs.get("scores") or {}).items()
        if score is not None
    ]
    results.append({"key": "passed", "score": int(bool(outputs.get("passed")))})
    results.append({"key": "latency_seconds", "score": outputs.get("seconds") or 0})
    return {"results": results}


def sync_dataset(client: Any, cases: list[DatasetCase]) -> str:
    """Create the dataset if needed, add the cases it lacks, update those whose label changed.
    Returns the dataset name."""
    if client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.read_dataset(dataset_name=DATASET_NAME)
    else:
        dataset = client.create_dataset(DATASET_NAME, description=DESCRIPTION)
    existing = {e.inputs.get("case_id"): e for e in client.list_examples(dataset_id=dataset.id)}
    wanted = {c.id: example_for(c) for c in cases}
    new = [ex for case_id, ex in wanted.items() if case_id not in existing]
    if new:
        client.create_examples(dataset_id=dataset.id, examples=new)
    for case_id, ex in wanted.items():
        old = existing.get(case_id)
        if old is not None and (old.outputs != ex["outputs"] or old.inputs != ex["inputs"]):
            client.update_example(
                old.id, inputs=ex["inputs"], outputs=ex["outputs"], metadata=ex["metadata"]
            )
    return DATASET_NAME


def upload(
    report: dict,
    *,
    client: Any = None,
    evaluate_fn: Callable[..., Any] | None = None,
    cases: list[DatasetCase] | None = None,
) -> str:
    """Log the run in `report` (a results/<run>.json) as an experiment; returns its name."""
    if client is None:
        from langsmith import Client

        client = Client()
    if evaluate_fn is None:
        from langsmith import evaluate as evaluate_fn  # type: ignore[assignment]
    assert evaluate_fn is not None

    results = [CaseResult.model_validate(c) for c in report["cases"]]
    by_id = {r.id: r for r in results}
    all_cases = cases if cases is not None else load_dataset()
    name = sync_dataset(client, all_cases)
    # Only the cases that were run: an experiment over a subset covers that subset.
    examples = [
        e for e in client.list_examples(dataset_name=name) if e.inputs.get("case_id") in by_id
    ]
    recorded = {r.id: recorded_outputs(r) for r in results}

    def target(inputs: dict) -> dict:
        return recorded[inputs["case_id"]]

    run_id = report["run_id"]
    outcome = evaluate_fn(
        target,
        data=examples,
        evaluators=[case_evaluator],
        experiment_prefix=run_id,
        description=f"Component metrics for {run_id} (corpgraph.evals.run)",
        metadata={
            "run_id": run_id,
            **{k: v for k, v in report.get("config", {}).items() if k != "models"},
        },
        client=client,
        max_concurrency=0,
    )
    return getattr(outcome, "experiment_name", run_id)
