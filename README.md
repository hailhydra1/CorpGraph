# CorpGraph

**Ask questions about a UK company's history and get answers cited to the exact filing page.**

*"Who was the ultimate parent in 2013?"* is often answered only inside a scanned PDF of old accounts. CorpGraph works out what the question needs, answers from Companies House registers when it can, and otherwise picks the right filing, finds the likely pages, reads only those, and cites its source.

![Asking who the ultimate parent company was in 2013: progress steps, the answer, then the cited page in the PDF viewer](docs/images/ask-demo.gif)

<sub>A real run on a laptop CPU, with the wait sped up: it took 186 s, almost all of it searching the scanned filing with OCR. The filing had been processed before, so the 4 chosen pages did not need reading again. Step times show when each step started. The "ß" in the quoted line is an OCR error for "B".</sub>

The answer links to the page it came from:

![The answer beside the PDF viewer, open at page 66 of the 2013 accounts](docs/images/cited-answer.png)

## What it does

- **Company snapshot:** search by name or number, then see the profile, officers, charges, previous names and filing history with a built-in PDF viewer.
- **Ownership chain:** follows persons with significant control upwards through UK companies and shows the result as a graph.
- **Questions with citations:** ownership, financial figures, officers on a date and company status. Progress streams to the browser as each step runs.
- **Says when it cannot answer:** for example, quarterly figures, forecasts, or a profit and loss account that was never filed.

![Ownership chain of Sky UK Limited, ending at Comcast Corporation](docs/images/ownership.png)

<details>
<summary>More screenshots: company overview and filing history</summary>

![Company overview](docs/images/overview.png)

![Filing history](docs/images/filings.png)

</details>

## How it works

```mermaid
flowchart TD
    Q[Question] --> P[Planner: LLM turns it into intent and period]
    P --> R{Can the registers answer it?}
    R -- yes --> REG[Answer from register data]
    R -- cannot be answered --> NO[Decline and say why]
    R -- needs filings --> S[Select filings by the date the accounts are made up to]
    S --> X{Is the figure tagged in iXBRL?}
    X -- yes --> TAG[Read the tag, no OCR]
    X -- no --> T[Page triage: bookmarks, text layer, fast OCR]
    T --> D[Docling reads only the chosen pages]
    D --> A[LLM answers with a quote for each fact]
    A --> V[Code checks each quote is on the cited page]
```

### Design decisions

- **Cheapest evidence first.** A question the registers can answer never opens a filing. A tagged iXBRL figure needs no OCR or language model to read it.
- **Match on the accounts date, not the filing date.** Accounts for 2012 are usually filed in 2013.
- **Page triage.** Running full layout analysis and OCR over a long scanned report is slow, so cheaper methods first pick the pages worth reading.
- **Quotes are checked by code.** An answer whose quotes cannot be found on the pages is marked *unverified*.
- **iXBRL is not trusted blindly.** In one real filing the tags dropped the minus sign that the printed accounts showed. Checks on sign, unit and period send doubtful tags to the PDF route.
- **Caching.** API responses expire after a set time. Downloaded filings and extracted pages are kept, because a filed document does not change.
- **No person-centric search.** Officer and owner names appear only in the context of the company being viewed.

## Evaluation

The methods, limitations and failures are written up in [EVALS.md](EVALS.md). The dataset has 112 questions over 21 companies. A model labelled them from the page images and register data. A person has checked a sample of 20 labels and agreed with all 20.

### End to end, held-out test set

75 questions on 10 companies that no prompt or rule had been tuned on. This run was made before the change to page finding described below, and has not been repeated since.

| Measure | Result |
|---|---|
| **Passed: correct answer, and the correct filing and page cited where one is expected** | **64/75 (85.3%, 95% CI 75.6-91.6%)** |
| Correct answer | 68/75 |
| Correct filing selected | 47/47 |
| Labelled page among those read | 37/47 |
| Wrong answers presented as answered | 3 |

- **Speed:** the median was 1.9 s when no PDF was needed and 74.5 s when one was (90th percentile 298.2 s). A first-time question on a filing would be slower, because later questions reused extracted pages.
- **Checking the scorer:** a person's verdicts matched the automatic scoring on 28 of 30 answers. This check was not blind, and 6 verdicts were revised after follow-up questions; with the first verdicts, 22 of 30 matched.

### Choosing how to find pages

66 questions whose answer is on a known page of a scanned filing. The correct filing is given, so this compares only page finding and what follows. `dev` was used to choose the method; `test` was not.

| Method | `dev` page found | `dev` correct | `dev` median time | `test` page found | `test` correct | `test` median time |
|---|---|---|---|---|---|---|
| Docling on every page | 19/19 | 19/19 | 131 s | 45/47 | 43/47 | 356.3 s |
| Fast OCR scan | 19/19 | 19/19 | 60.4 s | 45/47 | 42/47 | 145.6 s |
| Chain (what the app used until this test) | 17/19 | 17/19 | 48.3 s | 37/47 | 35/47 | 131.6 s |
| Contents page only | 7/19 | 7/19 | 35.3 s | 7/47 | 9/47 | 47.7 s |

- **A rule fixed before the first run picked the fast OCR scan**, using `dev` only.
- **The app now works that way on scans of up to 100 pages without bookmarks.** Longer ones still use a contents page, because on one 236-page scan it cut finding a figure from 633 s to 48.8 s. The 100-page line is a judgement: nothing between 66 and 236 pages was measured.
- **The saving applies to the first question about a filing.** Docling on every page can be reused by later questions. Counting that reuse over all 66 questions, full Docling took less total time than the fast OCR scan (7,249 s against 9,491 s).
- **The contents-page step hurt.** In the chain it can confidently pick the wrong section, so the OCR scan never runs.
- All 21 filings are scans without bookmarks, so this says nothing about digital PDFs. Each time is a single measurement on one laptop, and repeat timings varied.

## Limitations

- **UK companies only.** Annual accounts hold no quarterly figures.
- **It can be wrong.** The quote check proves that a quote is on the page, not that it supports the answer. All 3 wrong answers in the test run passed it.
- **Scanned filings are slow** and OCR makes mistakes.
- **Free model tiers** limit how many questions can be asked in a day.
- **The ownership graph shows current owners only.** The register of persons with significant control starts in 2016; earlier ownership has to come from filings.
- **No hosted demo yet.** Deployment and an MCP server are planned in [PLAN.md](PLAN.md).

## Tech stack

| Area | Tools |
|---|---|
| Backend | Python 3.11, FastAPI, httpx, pydantic, server-sent events |
| Documents | Docling, RapidOCR, pypdfium2, an iXBRL parser built on lxml |
| Models | LiteLLM with Groq and Gemini, structured outputs, LangSmith tracing |
| Frontend | React, TypeScript, Vite, React Flow, PDF.js |
| Storage and testing | SQLite, local files, pytest, Vitest, Ruff |

## Run it locally

You need Python 3.11, Node.js 20 or later, a free [Companies House API key](https://developer.company-information.service.gov.uk/), and a [Groq](https://console.groq.com/keys) or [Gemini](https://aistudio.google.com/apikey) API key. Developed on Windows with CPU only.

```powershell
git clone https://github.com/hailhydra1/CorpGraph.git
cd CorpGraph
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS or Linux: source .venv/bin/activate
pip install -e ".[dev]"
copy .env.example .env              # then add your keys
uvicorn corpgraph.api.main:app
```

In a second terminal:

```powershell
cd CorpGraph/frontend
npm install
npm run dev
```

Open <http://localhost:5173>. The first question that reads a scanned filing may take extra time while the document models load.

Tests:

```powershell
pytest              # backend
cd frontend; npm test
```

## Project layout

| Path | Contents |
|---|---|
| [corpgraph/qa/](corpgraph/qa/) | Planner, router, filing selection, page triage, extraction and answers |
| [corpgraph/ch/](corpgraph/ch/) | Companies House client, cache and rate limiting |
| [corpgraph/ownership/](corpgraph/ownership/) | Ownership chain |
| [corpgraph/filings/](corpgraph/filings/) | Filing history, documents and iXBRL |
| [corpgraph/evals/](corpgraph/evals/) | Dataset and evaluation scripts |
| [frontend/](frontend/) | Web app |
| [results/](results/) | Saved evaluation reports |

Company data and filings come from [Companies House](https://www.gov.uk/government/organisations/companies-house).
