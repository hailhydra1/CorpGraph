# CorpGraph — Project Plan (UK first)

> Put this file at the repo root as `PLAN.md`. It is the single source of truth for what to build.

## Instructions for Claude (read first in every session)

1. Read this file, then the **Status** section, then the last entries in `DEVLOG.md` (create it if missing).
2. Work on the **first unchecked feature** in the earliest unfinished phase, unless the user names a different one.
3. For each feature: briefly explain the design → implement it → add/update tests → run tests → walk the user through the key code.
4. A feature is done only when its **Done when** criteria pass. Then tick its box, update **Status**, and append one line to `DEVLOG.md` (`YYYY-MM-DD — feature — what changed — open questions`).
5. Never invent metrics. Every number in the README or quoted elsewhere must come from a script in this repo and be recorded in `EVALS.md`.
6. Companies House APIs change. Before implementing an endpoint, check the current official developer docs (endpoints, auth, rate limits — historically 600 requests per 5 minutes per key) and note anything surprising in `DEVLOG.md`.
7. **Personal data:** officer and PSC records name real people. Show only what Companies House shows for the company being viewed. Do not build person-centric search, profiles or cross-company aggregation of individuals.
8. Keep the stack below unless the user agrees to change it. Propose changes to this file; update it only after the user agrees.
9. **Never run `git commit` (or push) yourself.** After each feature, give the user a clear commit message in chat; the user commits.

## Status

- **Current phase:** 8 (in progress)
- **Last completed feature:** 8.3 Triage ablation (next: 8.4 Iterate + failure analysis)
- **Notes / decisions:** LangSmith account is in the APAC region (`CORPGRAPH_LANGSMITH_ENDPOINT=https://apac.api.smith.langchain.com`, project `corpgraph`). Python 3.11 only (local and Docker). Docker image build not yet verified. Commits are made by the user; Claude only supplies the message in chat. The 8.1 labels were made by Claude reading page images; a person checked a sample of 20 of 112 on 2026-12-01 and agreed with all of them (see EVALS.md 8.1 caveats); `dev` cases may be tuned on, `test` cases may not. 8.2 `test` run made on 2026-11-30 (64/75 end to end, page recall 37/47; EVALS.md 8.2); `dev` not run. The 30-answer human spot-check was done on 2026-12-01: 28/30 agree with the automatic score (22/30 before six verdicts were revised after Claude asked about them; not blind). Read the EVALS.md 8.2 caveats before quoting any number. The `test` failures have now been read: tune only on `dev`, and a held-out claim for a later fix needs new companies. 8.3 (finished 2026-12-03, EVALS.md 8.3): fast OCR alone found the labelled page on 64/66 scanned-filing questions against 54/66 for the old chain; the app now uses a contents page only in documents of more than 100 pages (the user's choice; the line between 66 and 236 pages is unmeasured). The 8.2 end-to-end run predates this change.

---

## What this project is

You give it a UK company: a name, or optionally a company number. It shows everything the free Companies House APIs offer: profile, status, addresses, officers, PSCs, a recursive ownership chain, and the full filing history with clickable PDFs.

**The USP is natural-language questions about the company's history**, such as "Who was the ultimate parent in 2012?" or "What was turnover in 2015?". The system:
1. works out what the question needs;
2. answers from structured API data where it can;
3. otherwise picks the right filings, finds the right pages without OCR-ing whole documents, extracts them with Docling, and answers with citations to the filing and page.

**Scope:** UK only (Companies House). Other countries are stretch goals.

**What it combines:**
- agentic tool use and routing,
- document AI on messy scanned PDFs,
- cost- and latency-aware processing (page triage),
- measured evals.

**LLM access:** All LLM calls go through the **LiteLLM Python SDK**, wrapped in one small module (`llm.py`) so nothing else imports provider SDKs directly. Pin an exact LiteLLM version in the lock file, and upgrade only deliberately after reading the release notes. Models and keys come from config, so any provider works, including an OpenAI-compatible endpoint such as the user's own LLM Gateway, if it exists. The project has **no dependency** on any other repo of the user's.

## Key domain facts (design depends on these)

- **Companies House public data API (free key):** company profile, registered office, officers (including resigned, with dates), PSCs (including ceased, with dates), filing history, charges, insolvency.
- **Document API (same key):** document metadata and content. Accounts are often available as **iXBRL/XHTML** (machine-readable) as well as PDF. Older filings are scanned image PDFs with no text layer.
- **The PSC register only exists from 2016.** Ownership before 2016 must come from filings, chiefly the accounts note "ultimate parent undertaking / controlling party".
- **Accounts are annual, not quarterly.** Many small companies file abridged, filleted or micro-entity accounts with no P&L. The system must say clearly when the data does not exist.
- **Use the accounts "made up to" date, not the filing date,** to match a question's year. Accounts for the year ending Dec 2012 are usually filed in 2013.
- Filings never change once filed, so processed results can be cached forever.

## Stack

| Area | Choice |
|---|---|
| Language / API | Python 3.11, FastAPI, httpx (async), pydantic |
| Data | Companies House public data API + Document API |
| Cache | SQLite for API responses (TTL) and processed pages (permanent); filesystem for PDFs |
| PDF handling | pypdf / pypdfium2 (text-layer check, outline, page split, render) |
| Fast OCR (triage) | RapidOCR or Tesseract at low resolution |
| Full extraction | Docling (layout + tables + OCR) on selected pages only |
| iXBRL | `ixbrlparse` or BeautifulSoup over the XHTML |
| LLM | LiteLLM SDK (pinned version) behind `corpgraph/llm.py`; Groq / Gemini free tiers by default; fallbacks + retries via LiteLLM; structured outputs via pydantic; LangSmith tracing via LiteLLM callbacks |
| Tracing / evals | LangSmith |
| Optional | Official MCP Python SDK (FastMCP) to expose the tools |
| Testing | pytest, pytest-asyncio, recorded JSON + sample PDFs as fixtures, ruff |
| Frontend | React + Vite + TypeScript, React Flow (ownership chain), PDF.js (viewer) |
| Deploy | Docker; backend on Hugging Face Spaces (CPU) or Render; frontend on Vercel |
| CI | GitHub Actions |

## Repo layout (target)

```
corpgraph/
  corpgraph/
    ch/            # Companies House clients: public data + document API, cache
    models/        # pydantic models
    snapshot/      # company snapshot assembly
    ownership/     # PSC chain
    filings/       # filing history, download, iXBRL detection
    qa/
      planner.py   # question -> intent, period, data needs
      router.py    # API-first answering vs filing path
      select.py    # filing selection
      triage.py    # page triage strategies
      extract.py   # Docling / iXBRL extraction
      answer.py    # answer + citations
    llm.py         # the only place that calls LiteLLM
    mcp/           # MCP server (later phase)
    api/           # FastAPI
    evals/
  frontend/
  tests/fixtures/
  PLAN.md  DEVLOG.md  EVALS.md  README.md
```

---

## Phase 1 — Foundations

- [x] **1.1 Skeleton.** Package, settings via `.env` (Companies House API key), ruff, pytest, Dockerfile.
  - *Done when:* tests and lint pass.
- [x] **1.2 Companies House client.** Async client with basic auth (API key), retries, backoff on 429, and a client-side rate limiter under the published limit. Add a SQLite response cache with TTL, plus a "record fixtures" mode.
  - *Done when:* tests prove the retry, rate-limit and cache behaviour offline.

## Phase 2 — Company snapshot (simple features)

- [x] **2.1 Company lookup.** The input has a `name` (required unless a number is given), `company_number` (optional) and `country` (optional; only UK is supported, so anything else returns a clear "not supported yet").
  - If the number is given, fetch the company directly. Otherwise search by name and return ranked candidates for the user to pick (never silently pick a wrong company).
  - *Done when:* exact number lookup, an ambiguous name (multiple candidates) and a not-found case are all tested.
- [x] **2.2 Snapshot.** Profile (status, type, incorporation date, SIC codes, accounts and confirmation-statement due dates), registered office, previous company names, officers (current + resigned, with dates), charges and insolvency (if present).
  - *Done when:* `python -m corpgraph.snapshot <number>` prints a full snapshot, and fixtures exist for 5 diverse companies (active, dissolved, a PLC, a small private company, one with charges).
- [x] **2.3 Snapshot API.** `GET /companies/search?q=` and `GET /companies/{number}`.
  - *Done when:* endpoint tests pass.

## Phase 3 — Ownership chain

- [x] **3.1 PSC retrieval.** Individual, corporate-entity, legal-person and other PSC kinds, active and ceased, with natures of control and dates. Statements ("no registrable PSC" etc.) are surfaced too.
  - *Done when:* tests cover each PSC kind.
- [x] **3.2 Recursive chain.** Follow corporate PSCs registered in the UK (using their registration number) upward. Stop at an individual, a non-UK entity (returned as an `external` node with name and country, with no guessing), a cycle, or the max depth. Returns a graph of nodes and edges (nature of control, source). Show multiple parents (e.g. a 50/50 joint venture) correctly.
  - *Done when:* there's a CLI, and its chains match hand-verified ones for 5 companies (saved as test cases).
- [x] **3.3 Chain API.** `GET /companies/{number}/ownership`.

## Phase 4 — Filings

- [x] **4.1 Filing history.** Full, paginated list with category, type code, date, description and **made-up date for accounts**, plus document availability.
  - *Done when:* tests include a company with 100+ filings.
- [x] **4.2 Document retrieval.** Fetch document metadata, list the available formats (PDF and/or iXBRL), then download and cache the PDF (or XHTML) permanently.
  - *Done when:* `GET /filings/{transaction_id}/document` streams the PDF, and metadata shows whether iXBRL is available.
- [x] **4.3 Basic local UI.** Search → pick a company → snapshot page with tabs for Overview, Officers, Ownership (React Flow chain) and Filings (list with a click-to-view PDF viewer). Local only for now.
  - *Done when:* the user can browse 5 companies end to end locally.

## Phase 5 — Question understanding & routing (USP part 1)

- [x] **5.1 LLM module + tracing.** Create `llm.py` on the LiteLLM SDK. It has:
  - model aliases from config (e.g. `fast`, `smart`, `vision`),
  - a fallback list (e.g. Groq → Gemini),
  - retries and timeouts,
  - structured-output helpers,
  - per-call token and cost logging.

  Wire LangSmith tracing for every LLM call and pipeline step from here onward.
  - *Done when:* one end-to-end trace is visible, and a test with a mocked provider failure shows the fallback working.
- [x] **5.2 Question planner.** An LLM with structured output turns a question into an intent and the data it needs.
  - Intents: `ownership`, `financial_figure`, `officers`, `status_event`, `address`, `other`.
  - Also: the target period (year, or an as-of date), the metric (e.g. turnover, profit before tax) and an `answerable_in_principle` flag. For example, a quarterly figure is not answerable from UK filings, so the system explains why.
  - *Done when:* there are 40 planner test questions with expected structured output, and ≥90% are exact matches.
- [x] **5.3 API-first router.** Answer straight from structured data when possible, with no PDFs:
  - current or post-2016 owners from PSCs (with ceased dates),
  - officers at a date from appointment and resignation dates,
  - status, names and addresses from the profile.

  Only fall through to the filing path when needed.
  - *Done when:* tests show each route, and "who were the directors in 2014?" is answered without any document fetch.
- [x] **5.4 Filing selection.** A deterministic first pass, with the LLM only for ambiguity:
  - map intent → filing categories (e.g. financial or pre-2016 ownership → accounts, ownership or shareholders → confirmation statements / annual returns);
  - match the target year on the **made-up date**;
  - prefer iXBRL-available documents for financial figures;
  - rank and return the top N with a short reason each.
  - *Done when:* filing-selection tests pass for 30 labelled questions.

## Phase 6 — Smart document processing (USP part 2)

- [x] **6.1 Page inventory.** For each selected PDF, record per page whether it has a text layer, the page dimensions, and any PDF outline/bookmarks. Detect a contents page in the first ~5 pages.
  - *Done when:* inventory works on a scanned and a digital fixture.
- [x] **6.2 Page triage strategies.** Each returns ranked candidate pages for the planner's intent, behind one interface:
  - (a) **outline / contents index**: use bookmarks or a parsed contents page to jump to sections (e.g. "Notes to the financial statements", "Profit and loss account");
  - (b) **text-layer keyword scan** for pages that already have text;
  - (c) **fast OCR keyword scan**: low-resolution OCR of every image page, scored against intent keywords (e.g. "ultimate parent", "controlling party", "turnover", "profit and loss");
  - (d) optional: **VLM page classification**, sending small page thumbnails to a vision model.

  Strategies chain (a) → (b) → (c), falling back when one finds nothing. Include neighbouring pages, since notes and tables often span pages.
  - *Done when:* each strategy is unit tested, and the chain picks the correct page in 8 of 10 fixture cases.
- [x] **6.3 Selective extraction.** Split the selected pages into a sub-PDF and run Docling on it (layout, tables, OCR for image pages). Cache the output per `(document_id, page)` permanently. Use a job queue with progress events, because processing can take time.
  - *Done when:* a 60+ page scanned accounts PDF is processed for a question in a fraction of the time of a full Docling run, with both timings logged.
- [x] **6.4 iXBRL fast path.** For financial questions where iXBRL exists, parse the tagged values (e.g. turnover, profit, net assets) with their period contexts and skip OCR entirely.
  - *Done when:* 5 fixture companies return the correct tagged values.

## Phase 7 — Answers

- [x] **7.1 Answer generation.** Pass only the extracted chunks and tables, plus structured data, to the LLM. The answer includes **citations to the filing and page**, which open the PDF viewer at that page. It clearly states when information is not in the filings (e.g. micro-entity accounts with no P&L) instead of guessing.
  - *Done when:* 10 questions are answered end to end with correct citations.
- [x] **7.2 Q&A API + UI.** `POST /companies/{number}/ask` streams progress events (plan → route → filings chosen → pages chosen → extracting → answer) over SSE. The UI shows each step live, then the answer with clickable citations.
  - *Done when:* a visitor can watch the pipeline work for an example question locally.

## Phase 8 — Evals

- [x] **8.1 Eval dataset.** 100–150 questions across ~20 companies, each verified by hand against the actual filing page.
  - Types: current ownership, historical ownership (pre-2016), financial figure for a year, officers at a date, status events, and unanswerable (quarterly, no P&L filed, before incorporation).
  - Store the expected answer **and** the expected filing + page.
  - *Done when:* `corpgraph/evals/dataset.jsonl` is complete and its method is described in `EVALS.md`.
- [x] **8.2 Component metrics.** Planner accuracy, route accuracy, filing-selection accuracy, **page-selection recall** (whether the answer page was among those processed), extraction accuracy for figures, end-to-end correctness (exact or normalised match where possible, LLM-as-judge otherwise, spot-checked against 30 human labels), citation accuracy, correct refusals, latency and cost.
  - *Done when:* the runner writes `results/<run_id>.json`, and the metrics are logged to LangSmith experiments.
- [x] **8.3 Triage ablation (headline result).** Compare full-document Docling vs. each triage strategy and the combined chain, on processing time, pages OCR'd, page recall and answer correctness.
  - *Done when:* the table is in `EVALS.md`, with the chosen default justified.
- [ ] **8.4 Iterate + failure analysis.** Fix the weakest component, re-run, and record before → after. Categorise the remaining failures (wrong filing, page missed, OCR or table error, wrong period, hallucination) with examples.
  - *Done when:* both are written up in `EVALS.md`.

## Phase 9 — MCP server

- [ ] **9.1 Expose the tools.** `search_company`, `get_snapshot`, `get_ownership_chain`, `list_filings`, `ask_filings` via FastMCP, over stdio and streamable HTTP. Tune the tool descriptions in Claude Desktop.
  - *Done when:* Claude Desktop can answer a historical-ownership question using the server.
- [ ] **9.2 Publish** to PyPI (`uvx corpgraph-mcp`), with a config snippet in the README.

## Phase 10 — Deployment

- [ ] **10.1 Production hardening.** The job queue survives restarts; caches go to persistent storage; Docling and OCR models are preloaded at startup; timeouts and size limits are in place (e.g. max pages processed per question).
- [ ] **10.2 Demo safeguards.** Per-IP daily question limit, a global cap and protection of the Companies House key. **Pre-process 5–10 showcase companies and questions**, so the demo is instant and works when quotas are exhausted.
- [ ] **10.3 Deploy.** Backend on HF Spaces (CPU, Docker); check its RAM and CPU are enough for Docling, or fall back to the iXBRL and fast-OCR paths. Frontend on Vercel. Include "waking up the server…" and processing-progress states.
  - *Done when:* it works from a phone, including after a cold start.
- [ ] **10.4 CI.** ruff + offline pytest on push.

## Phase 11 — Presentation

- [ ] **11.1 README.** In this order: pitch → live demo → GIF → architecture (Mermaid) → **triage ablation table** → eval results → design decisions (API-first routing, made-up date matching, page triage, iXBRL path, caching) → run locally → limitations (UK only, scanned quality, no quarterly data).
- [ ] **11.2 Demo video** (~2 min). Search a company → ownership chain → ask "who was the ultimate parent in 2012?" → watch the pages get picked → the cited answer opens the PDF page.
## Stretch (only after Phase 11)

- [ ] US support via SEC EDGAR behind the same interfaces
- [ ] Use the Companies House bulk accounts data product to answer financial questions without per-document fetches
- [ ] Group view: all subsidiaries under a parent (reverse lookup via corporate PSCs)
- [ ] Time slider on the ownership chain (owners as of any date)
