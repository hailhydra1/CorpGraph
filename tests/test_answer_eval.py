"""The end-to-end answer check (corpgraph/evals/answers.py): its labelled cases and its judging.

The live run is not part of the offline suite; what is tested here is that the judge cannot pass a
wrong answer: a right number with the wrong filing, the wrong page or an unverified quote fails.
"""

from corpgraph.evals.answers import Case, check, load_cases
from corpgraph.models.answer import Answer, Citation, FilingRead


def pdf_answer(
    *, text="Turnover was £178,131 thousand.", page=12, as_at="2024-12-31", verified=True
):
    return Answer(
        status="answered",
        text=text,
        method="pdf",
        citations=[
            Citation(
                source_id="S1",
                kind="page",
                label="x",
                transaction_id="T1",
                document_id="d",
                page=page,
                quote="Revenue 3 178,131",
                verified=verified,
            )
        ],
        filings_read=[FilingRead(transaction_id="T1", as_at=as_at, method="pdf", pages=[page])],
    )


CASE = Case(
    id="c",
    company="03781700",
    question="q",
    status="answered",
    method="pdf",
    contains=["178,131"],
    cite_as_at="2024-12-31",
    cite_pages=[12],
)


def passes(case: Case, answer: Answer) -> bool:
    return all(check(case, answer).values())


def test_a_right_answer_with_the_right_citation_passes():
    assert passes(CASE, pdf_answer())


def test_the_number_is_compared_on_digits_so_formatting_does_not_matter():
    assert passes(CASE, pdf_answer(text="Revenue: 178131 (in thousands)"))
    assert not passes(CASE, pdf_answer(text="Turnover was £178,132 thousand."))


def test_a_right_number_cited_to_the_wrong_page_fails():
    assert not passes(CASE, pdf_answer(page=13))


def test_a_right_number_cited_to_the_wrong_filing_fails():
    assert not passes(CASE, pdf_answer(as_at="2023-12-31"))


def test_an_unverified_citation_does_not_count():
    assert not passes(CASE, pdf_answer(verified=False))


def test_the_wrong_status_or_method_fails():
    wrong_status = pdf_answer().model_copy(update={"status": "not_found"})
    assert not passes(CASE, wrong_status)
    assert not passes(CASE, pdf_answer().model_copy(update={"method": "ixbrl"}))


def test_a_case_with_no_citation_requirement_does_not_look_at_citations():
    refusal = Case(id="r", company="1", question="q", status="not_answerable")
    answer = Answer(status="not_answerable", text="UK accounts are annual.")
    assert passes(refusal, answer)
    assert not passes(refusal, Answer(status="answered", text="x"))


def test_the_labelled_cases_are_well_formed():
    cases = load_cases()
    assert len(cases) >= 10
    assert len({c.id for c in cases}) == len(cases)
    for case in cases:
        assert case.question.strip() and case.company
        # A case that expects an answer says what the answer is and what it is cited to.
        if case.status in ("answered", "not_in_filing") and case.method != "register":
            assert case.contains, case.id
            assert case.cite_as_at, case.id
        if case.method == "pdf" and case.status == "answered" and case.company != "14431027":
            assert case.cite_pages, case.id
