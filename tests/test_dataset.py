"""The evaluation dataset's schema and checks (8.1). Offline."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from corpgraph.evals.dataset import (
    DATASET,
    DatasetError,
    check_dataset,
    load_dataset,
    summarise,
)
from corpgraph.evals.label import find_phrases, page_texts, parse_pages, render_pages
from corpgraph.models.dataset import DatasetCase
from tests.pdf_builders import build_pdf

VERIFIED = {"method": "page_image", "by": "test", "on": "2026-11-23"}
PAGE = {
    "kind": "filing_page",
    "transaction_id": "MzAxAbC",
    "made_up_date": "2024-12-31",
    "page": 39,
    "quote": "The ultimate parent undertaking is Bessel Capital S.a r.l.",
}


def case(**changes) -> dict:
    base = {
        "id": "fidessa-parent-2024",
        "company_number": "03781700",
        "company_name": "FIDESSA TRADING UK LIMITED",
        "question": "Who was the ultimate parent in 2024?",
        "type": "historical_ownership",
        "expected_status": "answered",
        "expected_method": "pdf",
        "expected_answer": "Bessel Capital S.a r.l.",
        "expected_values": ["Bessel Capital"],
        "evidence": [PAGE],
        "verification": VERIFIED,
        "split": "test",
    }
    base.update(changes)
    return base


def test_a_complete_case_is_accepted_and_exposes_its_pages():
    parsed = DatasetCase.model_validate(case())
    assert parsed.pages == {"MzAxAbC": [39]}


@pytest.mark.parametrize(
    "changes",
    [
        {"expected_values": []},  # answered, but nothing to check the answer against
        {"evidence": []},
        {"expected_method": None},
        {"company_number": "3781700"},  # not padded
        {"id": "Has Spaces"},
        {"split": "train"},
        {"type": "unanswerable"},  # no unanswerable_kind
        {"unanswerable_kind": "quarterly"},  # kind on an answerable type
        {"expected_status": "unverified"},
        {"verification": {**VERIFIED, "on": "yesterday"}},
        {"verification": {**VERIFIED, "method": "register"}},  # no register evidence
    ],
)
def test_inconsistent_cases_are_rejected(changes):
    with pytest.raises(ValidationError):
        DatasetCase.model_validate(case(**changes))


@pytest.mark.parametrize("missing", ["transaction_id", "made_up_date", "page", "quote"])
def test_a_page_evidence_needs_every_part(missing):
    evidence = {k: v for k, v in PAGE.items() if k != missing}
    with pytest.raises(ValidationError):
        DatasetCase.model_validate(case(evidence=[evidence]))


def test_page_numbers_count_from_one():
    with pytest.raises(ValidationError):
        DatasetCase.model_validate(case(evidence=[{**PAGE, "page": 0}]))


def test_register_evidence_names_no_filing_and_needs_a_snapshot_day():
    register = {"kind": "register", "source": "officers", "register_snapshot": "2026-11-23"}
    parsed = DatasetCase.model_validate(
        case(
            type="officers_at_date",
            expected_method="register",
            evidence=[register],
            verification={**VERIFIED, "method": "register"},
        )
    )
    assert parsed.pages == {}
    for bad in (
        {**register, "register_snapshot": None},
        {**register, "transaction_id": "abc"},
        {**register, "source": None},
    ):
        with pytest.raises(ValidationError):
            DatasetCase.model_validate(
                case(evidence=[bad], verification={**VERIFIED, "method": "register"})
            )


def test_ixbrl_evidence_has_a_filing_and_no_page():
    tags = {"kind": "ixbrl", "transaction_id": "abc", "made_up_date": "2025-12-31"}
    parsed = DatasetCase.model_validate(
        case(
            type="financial_figure",
            expected_method="ixbrl",
            evidence=[tags, PAGE],
        )
    )
    assert parsed.pages == {"MzAxAbC": [39]}
    with pytest.raises(ValidationError):
        DatasetCase.model_validate(case(evidence=[{**tags, "page": 3}]))


def test_unanswerable_cases_end_in_a_refusal_status_and_carry_no_values_to_find():
    refusal = case(
        id="quarterly-turnover",
        question="What was the turnover in Q3 2021?",
        type="unanswerable",
        unanswerable_kind="quarterly",
        expected_status="not_answerable",
        expected_method=None,
        expected_answer="Not answerable: UK accounts are annual.",
        expected_values=[],
        evidence=[],
        verification={**VERIFIED, "method": "by_definition"},
    )
    assert DatasetCase.model_validate(refusal).expected_status == "not_answerable"
    with pytest.raises(ValidationError):
        DatasetCase.model_validate({**refusal, "expected_status": "answered"})
    with pytest.raises(ValidationError):
        DatasetCase.model_validate({**refusal, "evidence": [PAGE]})  # a refusal has no evidence


def test_not_in_filing_must_cite_the_filing_that_says_so():
    base = case(
        id="bakery-turnover-2025",
        type="unanswerable",
        unanswerable_kind="no_pnl",
        expected_status="not_in_filing",
        expected_method=None,
        expected_values=[],
        verification={**VERIFIED, "method": "filing_text"},
    )
    with pytest.raises(ValidationError):
        DatasetCase.model_validate({**base, "evidence": []})
    assert DatasetCase.model_validate(base)  # PAGE is the evidence


def test_dataset_wide_checks_find_duplicates():
    one = DatasetCase.model_validate(case())
    same_id = DatasetCase.model_validate(case(question="Who owned it in 2024?"))
    same_question = DatasetCase.model_validate(
        case(id="other-id", question="WHO was the  ultimate parent in 2024?")
    )
    renamed = DatasetCase.model_validate(
        case(id="third", question="Another one?", company_name="FIDESSA LTD")
    )
    problems = check_dataset([one, same_id, same_question, renamed])
    assert any("id used 2 times" in p for p in problems)
    assert any("asked twice" in p for p in problems)
    assert any("several names" in p for p in problems)
    assert check_dataset([one]) == []


def test_load_names_the_bad_line(tmp_path: Path):
    path = tmp_path / "d.jsonl"
    path.write_text(json.dumps(case()) + "\n\n" + json.dumps(case(split="x")) + "\n")
    with pytest.raises(DatasetError, match=r"d\.jsonl line 3"):
        load_dataset(path)
    path.write_text("{not json\n")
    with pytest.raises(DatasetError, match="line 1"):
        load_dataset(path)


def test_summary_says_when_the_dataset_is_short_of_the_plan():
    text = summarise([DatasetCase.model_validate(case())])
    assert "1 questions over 1 companies" in text
    assert "NOT DONE" in text
    assert "human spot-checked: 0 of 1" in text


def test_the_committed_dataset_is_valid():
    """Whatever is in dataset.jsonl now must load and be consistent (it may still be unfinished)."""
    if not DATASET.exists():
        pytest.skip("no dataset yet")
    assert check_dataset(load_dataset()) == []


def test_parse_pages():
    assert parse_pages("3,5-7") == [3, 5, 6, 7]
    assert parse_pages(" 12 ") == [12]
    for bad in ("0", "7-5", "a"):
        with pytest.raises(ValueError):
            parse_pages(bad)


def test_render_pages_writes_one_image_per_page_and_rejects_pages_past_the_end(tmp_path: Path):
    pdf = tmp_path / "doc.pdf"
    build_pdf(pdf, [["page one"], ["page two"], ["page three"]])
    written = render_pages(pdf, [1, 3], tmp_path / "out", 1.0)
    assert [p.name for p in written] == ["doc-p001.png", "doc-p003.png"]
    assert all(p.stat().st_size > 0 for p in written)
    with pytest.raises(ValueError, match="3 pages"):
        render_pages(pdf, [4], tmp_path / "out", 1.0)


def test_page_texts_without_ocr_reads_text_layers_and_the_cache_and_skips_the_rest(tmp_path: Path):
    pdf = tmp_path / "doc.pdf"
    build_pdf(
        pdf,
        [["Turnover 94,452 161,328 and more text to pass the limit"], ["a scanned page"]],
        scan={2},
    )
    cache = tmp_path / "ocr.json"
    texts = page_texts(pdf, [1, 2], cache, ocr=False)
    assert "94,452" in texts[1]
    assert texts[2] is None  # a scan with nothing cached: never OCR'd here
    assert not cache.exists()
    cache.write_text(json.dumps({"2": "cached ocr text"}))
    assert page_texts(pdf, [2], cache, ocr=False)[2] == "cached ocr text"


def test_find_phrases_ignores_spacing_and_pages_without_text():
    found = find_phrases({1: "Ultimate  parent: Acme", 2: None, 3: "nothing"}, ["ultimate parent"])
    assert found == {"ultimate parent": [1]}
