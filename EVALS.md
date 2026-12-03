# EVALS

Every number quoted in the README or elsewhere comes from a run recorded here, produced by a script in this repo.

## 5.2 Question planner

**Script:** `python -m corpgraph.evals.planner` (calls the real models; not part of the offline test suite).
**Dataset:** `corpgraph/evals/planner_cases.jsonl`, 40 hand-written questions with expected plans. By intent: 14 financial_figure, 8 ownership, 5 officers, 5 status_event, 3 address, 5 other. By period: 19 year, 8 current, 7 none, 4 date, 2 range. 7 are should-refuse cases (quarterly, monthly, forecast, share price, a named person's other companies, an opinion, and an instruction-injection attempt).
**Scoring:** a case is an *exact match* when intent, period (kind, year, end_year, as_of), metric, ownership_focus and answerable_in_principle all equal the label. The free-text refusal reason is not compared. "Today" is fixed at 2026-06-15 so "last year" always means 2025.
**Models:** alias `fast` = Groq gpt-oss-20b, falling back to Gemini 3.5 Flash (served as whatever Gemini routes it to). The fallback fires when Groq's free tier is rate limited, so a run mixes both models; the mix is recorded in each result file.

| Run | Prompt | Exact match | Misses | Result file |
|---|---|---|---|---|
| 1 | first version | 34/40 = 85.0% (FAIL, need 90%) | 6, all in `period`: 5 plain present-tense questions answered `none` instead of `current`; "monthly turnover in March 2016" answered as a date instead of year 2016 | `results/planner-20261105-224255.json` |
| 2 | after one edit to the period rules (+2 worked examples, none from the dataset) | **37/40 = 92.5% (PASS)** | see below | `results/planner-20261107-010318.json` |

Run 2 misses:
- "Who controlled the company on 1 March 2014?": ownership focus `ultimate_parent`, expected `any_owner` (this passed in run 1, so it is run-to-run noise, not a fixed error).
- "What are the SIC codes?": period `none`, expected `current`.
- "What other companies does the director John Smith run?": read as `officers`, answerable. Expected `other`, not answerable (PLAN rule 7: no person-centric search). This is the one that matters: the planner alone does not enforce the rule, so the router (5.3) must also refuse it.

Per-field errors in run 2: intent 1, period 2, metric 0, ownership_focus 1, answerable 1.

**Caveats (read before quoting the number):**
- The prompt was changed once after seeing run 1's misses on the *same* 40 questions, so 92.5% is slightly optimistic for unseen questions. The 34/40 → 37/40 jump is within what one run of noise can do (one case flipped both ways between runs). Treat it as "about 85–93%", and re-measure on the 8.1 dataset, which is larger and should be held out from prompt tuning.
- Each run is a single sample; temperature is not set (Gemini degrades below 1.0), so repeats differ.
- 40 cases is small: one case is 2.5 percentage points.
- Cost/latency (run 2): median 1.26 s per question, about 68k tokens for the 40 questions (about 1.7k per question; most of it the prompt). Groq's free tier allows 8,000 tokens per minute, so about 4 questions a minute: this is why the runner waits and retries, and it matters for the demo limits in 10.2. LiteLLM has no price for these models, so no cost figure is recorded.

## 5.4 Filing selection

**Script:** `pytest tests/test_select.py` (offline, recorded filing histories; no model is called).
**Cases:** 30 labelled questions (`CASES` in the test file) on two real companies: Dyson UK Group (114 filings) and Greene King (accounts only, 52-week years, one amended set). By intent: 16 financial_figure, 9 ownership (3 ultimate parent, 1 immediate parent, 5 shareholders/any owner), 2 address, 2 status_event, 1 officers; 24 on Dyson, 6 on Greene King. The expected filings (form type and the date each speaks about) were read off the raw recorded JSON.
**Result:** 30/30 select exactly the expected filings in the expected order.
**Caveat:** the cases were written by the same hand that designed the rules, on two companies, so this shows the rules behave as specified (made-up date matching, pre/post-2016 categories, ties), not how accurate selection is on unseen companies. Filing-selection accuracy on the held-out 8.1 dataset is the number to quote.


## 6.3 Selective extraction vs full Docling run

**Script:** `python -m corpgraph.qa.extract <pdf> --intent financial_figure --metric turnover --no-cache --full` (result: `results/extract-20261111-015930.json`). Docling 2.150.0 with OCR and table structure on, CPU only (Windows, 16 cores), models already loaded before either timing starts, empty page cache.
**Document:** Tesco PLC annual report 2026, 236-page scanned PDF (no text layer on any page), cached by 4.2.

| Run | Pages read | Time |
|---|---|---|
| Page triage (outline, text, fast OCR of 40 pages) | 40 OCR'd | 426.0 s |
| Docling on the 8 pages triage chose | 8 | 90.8 s (extractor 90.5 s in Docling's own log) |
| Selective total (triage + extraction) | | 516.8 s |
| Docling over the whole PDF | 236 | 3,869.0 s (Docling's own log: 3,574.2 s; the rest is the per-page markdown export in our wrapper) |

Extraction alone is 2.3% of the full run; triage plus extraction is 13.4% (about 7.5x faster). Docling costs about 11.4 s per page here (90.8 s / 8). A separate 3-page trial took 39.5 s (13 s per page).

**Caveats (read before quoting):**
- One document, one question, one run; timings move with load and hardware.
- Triage OCR is most of the selective cost. The page cache makes a repeat of the same pages free, but the OCR text from triage is not cached on disk yet.
- **Not a correctness result (fixed afterwards: see "6.2 Page triage tuning" below).** Triage chose pages 6-8 and 16-20, which are the strategic report (KPIs, business model); only pages 7 and 19 mention revenue, and no page read was the group income statement. I did not locate the statement's page, so I cannot say what the right pages were, but the answer to "what was turnover" probably was not extracted. Page recall on real filings is what 8.2/8.3 measure.
- The comparison reads pages 1:1; the full run's per-page markdown export in our wrapper added about 5 minutes (295 s) on top of Docling's conversion.


## 6.2 Page triage tuning (after the 6.3 benchmark found the wrong pages)

**Script:** `python -m corpgraph.evals.triage_replay` (needs the two PDFs in `.cache/documents` and their OCR text in `.cache/ocr`, built once by `--build-ocr-cache`, about 30 minutes; result: `results/triage-20261112-224400.json`). It runs the real triage chain with OCR answered from saved text, on 12 labelled cases: Tesco PLC annual report 2026 (236-page scan) and Fidessa Trading UK Ltd accounts 2024 (39-page scan); 5 financial questions on Tesco (turnover, profit before tax, net assets, total assets, cash) plus employees, and on Fidessa the same minus cash plus ultimate parent. The labels (`corpgraph/evals/triage_cases.jsonl`) are the page that holds the answer, found by reading the OCR text of every page.

**What went wrong in the 6.3 run:** for a turnover question triage chose pages 6-8 and 16-20 (strategic report); the income statement is on page 123. Causes: the contents page is on page 6 and triage looked in the first 5, and it is in two columns, which the strict parser cannot read; a page mentioning "revenue" twice counted as found (min score 3); and OCR read the first 40 pages in order, so it never got near page 123.

**Changes:** contents looked for in the first 8 pages of a scan of 30+ pages, with a tolerant parser for scanned contents pages (looks for the wanted titles and takes the number after them; the section ends at the next larger page number listed, the last entry runs to the end); a page whose first lines are the section's title ("Group income statement") scores +6, for statements, directors' report and company information only; confident needs 6 for a financial figure (was 3); `Profit/(loss) before tax` wording added; employees are scanned from the front of the notes (was from the back); when the pages do not fit the OCR budget, a header scan (OCR of the top 35% of each page) finds the titled pages and only those are read in full.

| Chain | Answer page among the pages sent to extraction | Answer page ranked first |
|---|---|---|
| Full chain (contents page readable) | **12/12** | 11/12 |
| No contents page (outline removed) | 11/12 | 9/12 |

Before the changes: 0 of the 5 Tesco financial questions found the right page (measured on the no-contents path, which was the only one reachable then, with the old scoring). I did not measure the old code on the Fidessa document, or the old code's employees case.

Real OCR on the real scan (CPU, one run each; taken from the CLI output, not saved in `results`):

| Question | Path | Pages chosen | Time |
|---|---|---|---|
| turnover, before | 45 pages of OCR from the front | 6-8, 16-20 (wrong) | 426 s |
| turnover, after | contents page (page 6), 9 pages of OCR | 122, 123, 124 (right) | 48.8 s |
| net assets, after | contents page, 9 pages of OCR | 124-126, 201-203 (includes the parent company's balance sheet) | 39.7 s |
| turnover, no contents page | title strips of all 236 pages + 3 full pages | 122-125 (123 ranked first, score 16) | 633 s |

**Caveats (read before quoting):**
- Two documents and 12 cases, tuned on the same cases that score them, so 12/12 shows the changes fix what was seen, not how they generalise; the 8.1 dataset is the held-out measure. Labels were made by reading OCR text. Both are public annual reports (one very large, one mid-sized); no micro-entity small-company accounts were tested.
- The replay answers a title strip with the first 5 lines of the saved page text. On two real pages the strip did read the running header and the title in its first lines, and the real no-contents run agreed with the replay (page 123 first), but strips on other layouts may read less.
- The no-contents fallback is correct but slow: 633 s for a 236-page report, about 2.6 s per title strip (0.4-1.9 s when measured alone), because OCR text is not cached between runs yet.
- Employees without a contents page still fails (the note has no title at the top of its page). The header scan does not apply to ownership or status questions (their phrases start ordinary sentences); those are read from the back as before.
- "Ranked first" misses: profit before tax without a contents page ranks the APM page "Income statement" (219) above the real statement; cash ranks the balance sheet (125) above the cash flow statement (128). The right page is still among the pages sent on.


Since 8.3, the contents page is used only in documents of more than 100 pages (see 8.3, "The change made to the app").


## 6.4 iXBRL fast path

**Check:** `pytest tests/test_ixbrl_fixtures.py` (offline, 58 tests). **Data:** `tests/fixtures/ixbrl/`, the XHTML accounts of 7 real small companies as Companies House serves them (names of directors, secretaries and auditors replaced by `REDACTED`; every number untouched, checked by comparing the parsed facts before and after).

**How the expected values were made:** not from the parser. For six of the seven filings the printed figures were read by eye from the same filing's PDF, rendered to an image (these PDFs have no text layer); the seventh (a dormant company) uses its displayed text. The test file lists each expected value.

| Result | Count |
|---|---|
| Tagged values equal to the printed accounts (current and comparative column both checked) | 25 of 25 metric/filing pairs (7 filings; turnover, gross profit, operating profit, profit before tax, profit for the year, net assets, cash, employees) |
| Figures the filing says are absent, correctly reported as `not_in_filing` and not sent to OCR | 10 of 10 (income statement not delivered under s.444; dormant company) |
| Tags that are missing or not trustworthy, correctly sent to the PDF path (`not_tagged`) | 9 of 9 |

**What the real filings taught (each is a test):** one filing's tags carry no minus sign where the printed accounts show brackets, so its tagged profit before tax (+16,848), profit (+16,848) and net assets (+137,504) are the opposite sign of the printed loss and net liabilities; the same file tags its employee count in pounds and dates its balance sheet at the start of each year. Reading those tags blindly would have returned three wrong numbers, so the parser records when the page prints a value negative while the tag is positive, and the figures module refuses a metric whose tags fail that check, a unit check (money in a currency, counts not) or a reporting-period check (a value must exist for the period the report covers). Another filing reports in euros, tags a pre-tax loss in a note although the income statement was not delivered, and uses `scale="-2"` for a tax rate; a third has a first period of 8 Aug 2023 to 31 Oct 2024 as its comparative.

**Speed (measured here, best of 5, CPU):** parsing and reading all nine metrics took 1 ms (18 kB file) to 10 ms (168 kB file) on these seven files, with no OCR. For comparison the OCR route took 49 s (contents page readable) to 633 s (no contents page) for one metric on a 236-page scan (see 6.2 tuning), on a different, much larger document: not a like-for-like benchmark, only the order of magnitude of what the fast path skips.

**Live check:** `python -m corpgraph.qa 02201553 "What was the turnover in 2024?"` planned the question, chose three filings, and read £2,826,225 from the 2024 accounts' tags and the same figure from the 2025 accounts' comparative column.

**Caveats (read before quoting):**
- **Coverage is the main limit.** Of 18 larger companies already in the test fixtures (Dyson, Greene King, Rolls-Royce and others), the latest three accounts of every one were PDF-only; iXBRL was found only for small and micro companies. And among those, most tag only a balance sheet (the income statement is often not filed), so the fast path answers a minority of financial questions. How many is an 8.x measurement over the dataset, not something these seven files show.
- Seven filings is a small, selected sample (chosen because they tag profit-and-loss concepts or showed an edge case), and the trust checks were written after seeing one of them fail; they catch what was seen, not every way a preparer can mis-tag. The bracket check only sees a bracket right next to the tag, so a bracket opened higher in the markup is missed.
- Nothing is derived: total assets is not summed (UK balance sheets state total assets *less current liabilities*), and net assets is read only where tagged (three of the seven filings do not tag it, and a fourth tags it with the wrong sign).
- Three of the seven files print their period as `31.10.25`; the two-digit year is not guessed, so those date tags are listed as problems and the period comes from the numbers' contexts.


## 7.1 Answer generation (end to end)

**Check:** `python -m corpgraph.evals.answers` (live: Companies House, models, OCR, Docling; writes `results/answers-<ts>.json`). **Data:** `corpgraph/evals/answer_cases.jsonl`, 12 questions on 9 companies. Expected answers were read off the filings (the iXBRL ones in 6.4 from the PDF page images, the scans from the OCR'd page by eye), not off the pipeline. A case passes only if all of these hold: the verdict (`status`) and the source (`method`) are the expected ones, every expected string is in the answer, and there is a **verified** citation of the right filing (by the date its accounts are made up to) and, for a scan, of the right PDF page. A right number on the wrong page fails.

| Run | Result |
|---|---|
| First run (2026-11-13) | 5 of 12 |
| Final run (2026-11-20, `results/answers-20261120-012444.json`) | **12 of 12** |

Final run by path: 4 figures read from iXBRL tags (1-2 s each, no OCR), 1 "not delivered" answer from the filing's own s.444 statement, 1 register answer (officers on a date, no filing opened), 1 refusal (quarterly), and 5 from scanned PDFs: Cyberteq profit before tax p4, Fidessa turnover p12, Fidessa average employees p26, Fidessa ultimate parent p39, Tesco turnover p123 (a 236-page scan). Each page citation carries a quote that code found on the page.

| Scanned-PDF question | Total | Triage | Answer step |
|---|---|---|---|
| Tesco turnover (236 pages, contents page found) | 43.5 s | 40.4 s | 1.2 s |
| Fidessa turnover (39 pages) | 15.7 s | 14.4 s | 0.6 s |
| Fidessa ultimate parent | 14.6 s | 13.3 s | 0.7 s |
| Fidessa average employees (no contents page) | 168.3 s | 165.7 s | 1.7 s |

**What the first run's failures were (and what fixed them):**
- *Planner called a started year "the future" (3 of 12).* In November 2026 "turnover in 2025/2026" came back `answerable: false`, from `gpt-oss-20b` about 1 time in 4 (measured over 4 runs); the larger model did it too once. Fix: not another model call, because dates settle it. If the reason says "future"/"not yet" and the period is not after today and the question has no forecast wording ("will", "forecast", "expect", ...), the claim is withdrawn; if no accounts exist yet, filing selection says so. A forecast ("what will turnover be in 2026") and other reasons (quarterly) keep their verdict. 8 unit tests.
- *Rate limits (5 of 12).* The runner now waits and re-asks when every model is busy; the free Groq tier is 8,000 tokens a minute.
- *Docling's table padding cut the answer off (Fidessa employees).* The page was read correctly and shown to the model, but Docling pads each table column to its widest cell and repeats merged cells, so the page was 15,000 characters for 1,600 of content, and the 6,000-character cap removed the staff-costs note. `_clean` now collapses whitespace, separator dashes and repeated merged cells (no word or digit changes, so quotes still match); the same page is now 1.6 kB. Found by reading the cached page, not by guessing.

**Planner re-measured** after its prompt changed (one sentence on "the future" and one example): 37 of 40 (92.5%) on the final code; 36 of 40 (90.0%) on the run in between. The misses move between runs and are all in `period` or other fields unrelated to the change, so this is model noise, and the 5.2 caveat stands (prompt tuned on these 40 questions).

**Caveats (read before quoting):**
- 12 cases, written by the same person who built the pipeline, 5 of them on documents the triage was tuned on (Tesco 2026, Fidessa 2024). 12 of 12 shows the pipeline works end to end on these; it is **not** an accuracy estimate. The held-out measure is the 8.1 dataset.
- The cases that pass were partly fixed after failing (above), so the first run (5 of 12) is the honest before.
- Extraction times are not in the table: the Docling output of these pages was already in the on-disk cache from earlier runs (extract step about 0.003 s, Tesco 0.16 s). Cold, Docling on Tesco's 8 pages took about 90 s (6.3). The triage times are real OCR runs, not cached (OCR text is still not cached on disk).
- Fidessa employees took 168 s because that filing has no readable contents page, so triage OCRs a title strip of each page.
- Answers on page text come from `gpt-oss-120b` (Groq) and, when that is rate limited, Gemini; the model is recorded per call in the results file. Gemini names are not pinned (see 5.1), so a re-run on a later day may use a different model.
- One Fidessa citation (an extra table-row quote) was marked unverified because a quote of 6 digits is too short to prove anything; the answer still has a verified citation of the same page and says so in a caveat.
- Citations to iXBRL tags and registers have no page: they point at the filing, not a place in it.


## 8.1 Eval dataset

**File:** `corpgraph/evals/dataset.jsonl`, one labelled question per line. **Checks:** `python -m corpgraph.evals.dataset [--live] [--text]` (schema in `corpgraph/models/dataset.py`; `--live` confirms with Companies House that every cited filing exists, is made up to the stated date and is long enough to hold the cited page; `--text` looks for the expected values in each cited page's own text). **Labelling helper:** `python -m corpgraph.evals.label accounts|find|render`.

**Size:** 112 questions over 21 companies (the plan asks for 100-150 over about 20). 98 are answerable and 14 are not.

| Type | Questions | | Expected verdict | Questions |
|---|---|---|---|---|
| financial figure | 40 | | answered | 98 |
| historical ownership | 26 | | not_answerable | 6 |
| status event | 16 | | refused | 5 |
| current ownership | 10 | | not_in_filing | 3 |
| officers at a date | 6 | | | |
| unanswerable | 14 | | | |

Unanswerable by reason: quarterly or monthly 4, before incorporation 3, no profit and loss account delivered (dormant or s.444) 3, a person's other roles or address 2, future 2.

**Method.** Each case holds the question, its type, the verdict a correct system gives (`expected_status`), strings the answer must contain, and the **evidence**: for a filing, the transaction id, the date the accounts are made up to, the PDF page (a position in the PDF, not the printed page number) and a quote copied from it. A figure or a parent was labelled only after the page was rendered to an image and read; `find` (OCR) was used only to point at where to look, so no label comes from the pipeline being evaluated. 69 cited pages in 22 filings. Every case says how it was verified, because the methods are not equal:
- `page_image` (69 cases): read off the rendered page. The only kind with a page, so the only kind page recall (8.2) can use.
- `register` (32): compared with the Companies House register on 2026-11-23. This checks the router's logic, not the data, since the pipeline reads the same API; these will drift as registers change.
- `by_definition` (11): no filing could answer it (a quarterly figure, a period before incorporation, a forecast) or policy forbids it (PLAN rule 7).

Filings are Companies House PDFs from 1999-2026; most large-company cases are scans of 2012-2015 accounts, the case the page triage exists for, and the small-company cases are mostly iXBRL filers.

**Split.** `dev` cases may be used to tune prompts and rules; `test` cases may not. A company the pipeline was already tuned on (Fidessa, Tesco PLC and Tesco Stores, the 6.4 iXBRL fixtures) is `dev` only. **dev: 37 questions over 11 companies. test: 75 questions over 10 companies** that no prompt or rule was tuned on (Vodafone, Boots UK, Asda Stores, Jaguar Land Rover, Sainsbury's Supermarkets, J Sainsbury plc, Argos, Sky UK, Oranje-Nassau Energie Hanze (UK), Rand & Allen). Test mix: 28 figures, 19 historical ownership, 10 status events, 8 unanswerable, 7 current ownership, 3 officers. The planner (5.2) and triage (6.2) were tuned on cases that are not in this dataset, so their scores are re-measured here in 8.2.

**Hard cases on purpose** (each is flagged in its `note`):
- Wrong sign: Cyberteq's profit before tax and net assets are printed in brackets (a loss, net liabilities) while the iXBRL tags drop the sign; the OCR text of the net assets page also lost the brackets.
- Wrong period or currency: Boots UK's 2015 accounts cover 17 months; Oranje-Nassau reports in US dollars; Dadex in euros; March, June and 52-week year-ends (Argos, Vodafone, Sky, Sainsbury's) must be matched to a year by the made-up date.
- Ownership that changed: Boots (AB Acquisitions to Walgreens Boots Alliance), Asda (Wal-Mart Stores, Inc. to Walmart Inc.), Oranje-Nassau (a 2013 sale stated in the 2012 accounts), Fidessa (to ITT S.a r.l. in 2018), Sainsbury's Supermarkets (J Sainsbury plc, now a new holding company).
- Look-alike numbers: Sainsbury's Supermarkets shows "underlying profit before tax" (646) beside profit before tax (810); the 2013 comparative in Jaguar Land Rover's accounts is restated.
- Renamed companies: the 2013 Sky accounts are headed "British Sky Broadcasting Limited".
- A filing that says nothing: three companies chose not to deliver a profit and loss account, or are dormant, so turnover is `not_in_filing`.

**What the independent check found (`--text`, 66 cited pages compared).** 4 warnings, all OCR slips on poor scans, not label errors: Argos's profit before tax reads 43,991 in the OCR text but the page prints 43,992 (and 60,773 minus 16,781 is 43,992); two Argos parent names and one Boots parent name are garbled in the OCR but plain in the page image. The page images are the source of truth. Reading the images also overturned the OCR text twice (Cyberteq's net liabilities, Argos's profit), which is why `find` is never used as the label.

**Caveats (read before quoting anything):**
- **The labels were made by a model reading page images; a person has checked 20 of the 112** (`human_spot_checked`). On 2026-12-01 they agreed with all 20, and no label changed. The 20 were drawn from the 69 labels that cite a page: at random with a fixed seed, with set numbers per type (11 financial figures, 7 historical ownership, 2 not in filing) and spread over companies (17 companies, 20 filings; 11 `test`, 9 `dev`). The check was not blind: each page was shown beside the expected answer and quote. The other 92, including every register label, are unchecked, so do not describe the dataset as hand-verified.
- Register-based labels (32) were read from the live registers on 2026-11-23 and will drift; they test the logic, not the data.
- `expected_values` are matched on letters and digits, so they cannot check a sign (a loss reads as the same digits) or that an answer lists *only* the right people; where that matters the `note` says "read the answer". A date written in words ("4 March 2019") will not match "2019-03-04", which is how the router writes dates.
- Large-company cases are mostly one filing per company (two for Boots and Asda): 112 questions is not 112 independent samples, and one percentage point is about one case.
- Officer names are used only for two listed-company boards (Tesco PLC, J Sainsbury plc), whose directors are public figures and already in the repo's fixtures; no private individual is named (a small company's two private controlling parties were deliberately left out, PLAN rule 7).


## 8.2 Component metrics

**Script:** `python -m corpgraph.evals.run` (live: Companies House, models, OCR, Docling).

### Held-out `test` run, 2026-11-30

`results/eval-20261130-132406.json`: all 75 `test` cases (10 companies that no prompt or rule had been tuned on), pipeline code at commit `8d30f14`, unchanged during the run. Started as the 28 register and refusal cases (`--split test --methods register,ixbrl,refused,not_answerable`; none of them is iXBRL), then completed with `--split test --resume eval-20261130-132406 --langsmith`. LangSmith experiment `eval-20261130-132406-940ba137`; its feedback, read back through the API, matches the local counts on all 15 metrics and on passes. The `dev` split was not run.

**64 of 75 passed end to end (85.3%, 95% CI 75.6-91.6%): the answer is correct and the citation is of the labelled filing and page. No case raised an error.** A question that must be declined needs no citation.

| Metric | Result | Rate | 95% CI |
|---|---|---|---|
| planner intent | 67/67 | 100% | 94.6-100 |
| planner answerable | 72/72 | 100% | 94.9-100 |
| planner period | 57/57 | 100% | 93.7-100 |
| route | 75/75 | 100% | 95.1-100 |
| filing selection (also first choice) | 47/47 | 100% | 92.4-100 |
| **page recall** | **37/47** | **78.7%** | 65.1-88.0 |
| labelled page ranked first | 29/47 | 61.7% | 47.4-74.2 |
| extraction (only where the labelled page was read) | 36/37 | 97.3% | 86.2-99.5 |
| status | 70/75 | 93.3% | 85.3-97.1 |
| values | 61/67 | 91.0% | 81.8-95.8 |
| **correct, end to end** | **68/75** | **90.7%** | 82.0-95.4 |
| citation | 56/67 | 83.6% | 72.9-90.6 |
| refusal, exact label | 7/8 | 87.5% | 52.9-97.8 |
| answerable questions not refused | 67/67 | 100% | 94.6-100 |

| By expected method | Passed | | By question type | Passed |
|---|---|---|---|---|
| register | 20/20 | | financial figure | 23/28 |
| not answerable / refused | 8/8 | | historical ownership | 13/19 |
| **PDF** | **36/47** | | current ownership | 7/7 |
| | | | officers at a date | 3/3 |
| | | | status event | 10/10 |
| | | | unanswerable | 8/8 |

No case in `test` is expected to be answered from iXBRL, so this run says nothing about that path (see 6.4).

**Latency and cost** (one laptop, CPU, one question at a time):

| Questions | n | Median | p90 | Max |
|---|---|---|---|---|
| no PDF read | 28 | 1.9 s | 29.8 s | 64.0 s |
| PDF read | 47 | 74.5 s | 298.2 s | 789.5 s |
| PDF read, some pages new to Docling | 24 | 134.6 s | 332.9 s | 789.5 s |
| PDF read, every page already cached | 23 | 35.3 s | 244.9 s | 380.3 s |

Median per step where it ran: triage 52.8 s, extract 9.0 s, answer 1.4 s, plan 0.8 s. **The all-PDF latency is lower than a first-time question would take:** the 111 distinct pages extracted were all new at the start of the run, but later questions on the same filing reused them (23 of 47 PDF questions ran Docling on nothing). Triage OCR is not cached on disk, so it was paid every time. 130 pipeline model calls, 264,404 prompt and 37,921 completion tokens (gpt-oss-20b 62, gpt-oss-120b 55, Gemini 13), plus 3 judge calls. LiteLLM has no price for the Groq models, so the recorded cost ($0.027) covers only the 13 Gemini calls and is not the cost of the run.

**The 11 failures.** The "first failing stage" is `page_selection` for 10 and `answer` for 1, but the first stage hides differences that matter:

| What the reader got | n | Cases |
|---|---|---|
| **A wrong answer shown as answered** | 3 | Boots immediate parent 2015, Asda ultimate parent 2017, Argos immediate parent 2014 |
| A correct answer cited to a page or filing other than the labelled one | 4 | Boots ultimate parent 2015 (right filing, page 11 not 21); Asda turnover and profit before tax 2017 (the 2018 accounts' comparative column); Argos ultimate parent 2014 (another filing) |
| "I did not find it" | 3 | Jaguar Land Rover turnover, profit before tax and profit for the year, 2014 |
| The labelled answer, marked `unverified` | 1 | Vodafone ultimate parent 2013 |

- **The three wrong answers fail twice.** Triage missed the labelled page, and then the answer step accepted a quote that is on the page but does not state what was asked: "wholly owned subsidiary of ASDA Group Limited" was given as Asda's *ultimate* parent; a sentence calling Home Retail Group (UK) Limited "an intermediate parent", about a credit facility, as Argos's *immediate* parent; a sentence naming Walgreens Boots Alliance "the Company's new ultimate parent" as Boots's *immediate* parent. The quote check proves a quote is on the page, not that it supports the claim. `hallucinated: 0` in the summary counts only unanswerable questions that got an answer, not these.
- **Vodafone is the quote check working.** The model's quote left out a clause from the middle of the page's sentence, so it was not on the page as written.
- **The one extraction miss still passed.** Docling's OCR read "BSkyB Group" as "BSkyß Group" (Sky ultimate parent 2013); the model answered with the right spelling.
- **The contents-page strategy did much worse than the OCR scan.** On the labelled filing, the labelled page was among the pages sent on in 5 of 12 triage calls decided by `outline` and 32 of 35 decided by `fast_ocr`. This is not a head-to-head comparison (the chain decides which strategy gets which document; 8.3 is the comparison). In the Jaguar Land Rover 2014 and Asda 2017 figure cases `outline` stopped one page short of the labelled page, was "confident", and the OCR scan never ran. A possible cause, **not confirmed** (the trail does not keep each strategy's notes): the printed-to-PDF page offset is found by looking for the section title in a page's first lines, which an auditor's report that names the statements can also satisfy.

**Read by hand (by Claude, not by a person):** every passing answer was read beside its label and none contradicted it, including the three losses, the US dollar figures and the 17-month Boots period. Several pass more easily than a reader would like: for "When was the company incorporated?", "When was it dissolved?" and "When did it stop being called ...?" the headline says only the status and the date is in the evidence lines below; for "Who was appointed / resigned in 2013 / 2014?" the headline gives counts and the evidence lines list the whole board with dates, without singling out the people asked about.

### Human spot-check of the automatic scoring, 2026-12-01

A person marked 30 answers of this run correct or incorrect (`results/eval-20261130-132406-human.jsonl`): all 7 automatic failures and 23 of the 68 automatic passes. This compares "correct", not the citation. **They agreed with the automatic score on 28 of 30.**

| | n |
|---|---|
| automatic pass, person says incorrect | 0 of 23 |
| automatic fail, person says correct | 2 of 7 |
| agreement on the answers the model judge decided | 2 of 3 |

The two disagreements:
- **Vodafone ultimate parent 2013.** The answer names the expected company but is marked `unverified`, which the automatic score counts as wrong whatever the text says.
- **Boots immediate parent 2015** (decided by the model judge). The answer names Walgreens Boots Alliance, Inc. The person marked it correct and kept that verdict when asked; no reason was recorded. Claude then re-read the cited page: note 25 on PDF page 21 says the immediate parent was Alliance Boots Holdings Limited and the ultimate parent Walgreens Boots Alliance, Inc. That supports the label and the automatic fail. The table counts the person's verdict as given, and the answer stays listed above as wrong.

**How it was done, and why it is weaker than a blind check:**
- Each answer was shown on a local page beside the expected answer, with the labelled filing page (17 answers) or a link to the live register (10); 3 had no source. The automatic score was not shown and the order was new.
- **Not blind:** before labelling, Claude had told the person which 7 answers were automatic failures.
- **6 verdicts were changed after a question from Claude.** The person first marked 6 register answers incorrect (two incorporation dates, one dissolution date, two former names, one list of directors) whose first line does not give the dates or names asked for; the lines under it do. Claude asked about those six, saying where the facts were, and the person changed all six to correct. All six had been disagreements with the automatic score: **with the first verdicts, agreement was 22 of 30.** The first verdicts support the point under "Read by hand": these answers are hard to read.
- 30 answers, chosen to include every failure, from one labeller. 28 of 30 is not an agreement rate for all 75.

**What this number does and does not show:**
- Labels were made by a model reading page images; **a person has checked only 20 of 112** (8.1; after this run, no label changed). The automatic scoring has had only the limited human check above.
- 75 questions over 10 companies, mostly one or two filings each: they are not independent samples, so the confidence intervals are narrower than the real uncertainty.
- Planner 100% is not comparable with the 92.5% of 5.2: these questions are fewer in kind and phrased more regularly. Two name-change questions passed only because `gpt-oss-20b`'s invalid plan fell back to Gemini.
- Filing selection 47/47 is on questions that name a year and companies with ordinary annual accounts.
- **After this run, `test` is no longer unseen for page selection and the answer step:** its failures have now been read in detail. The 64/75 above was measured before that. A later change informed by these failures, even one tuned only on `dev`, makes a new `test` score weaker evidence; a fresh held-out set (new companies) would be needed to claim a held-out improvement.

### Running it

The report in `results/` leaves out the text of the extracted pages, which can name people (PLAN rule 7). The full trail is in `results/<run_id>.jsonl`, which git ignores; `rescore` needs it and says so if it is gone.

```
python -m corpgraph.evals.run --methods register,ixbrl,refused,not_answerable   # cheap: minutes, no OCR
python -m corpgraph.evals.run --split test                                     # the held-out number
python -m corpgraph.evals.run --resume <run_id>                                # after an interruption
python -m corpgraph.evals.run rescore results/<run_id>.json                    # new metrics, no re-run
python -m corpgraph.evals.run upload results/<run_id>.json                     # LangSmith experiment
python -m corpgraph.evals.run spot-check results/<run_id>.json --n 30          # sample for a person
```

**How it works.** For each case the real pipeline is run on the labelled question, with the heavy tools and the progress events wrapped so the runner keeps the whole trail (plan, route, filings chosen, pages triaged and ranked, the text Docling returned for each page, the answer), not just the final answer. `corpgraph/evals/metrics.py` compares that trail with the label; it is a pure function, so a saved run can be re-scored when a metric changes. Each finished case is appended to `results/<run_id>.jsonl` at once (a full run is hours: scanned filings take 15-170 s each and the free model tiers allow a few thousand tokens a minute, so the runner waits out rate limits and `--resume` continues). `results/<run_id>.json` holds the config (split, git commit, models, the fixed "today" of 2026-11-23, the day the labels were read), the summary and every case. Percentages come with a 95% Wilson interval, because with 5-40 cases per metric the rate alone says too much.

| Metric | Passes when | Cases it applies to |
|---|---|---|
| planner intent | the plan's intent is the one the question type implies (ownership, financial_figure, officers, status_event) | answerable question types (not the 14 unanswerable) |
| planner answerable | `answerable_in_principle` matches the label | answered / not_in_filing (True) and not_answerable (False); not `refused`, which the planner or router may decline |
| planner period | the plan's year (or date's year) equals the one year the question names, or `current` when it says now/current | questions that name exactly one year, or say "now"; not scored where the question fixes no period |
| route | register route for a register label; `filings` for a filing label; stopped (planner or router declined) for a refusal | all |
| filing selection | a labelled filing is among those chosen (recall); `top1`: it is the first | cases labelled with a filing and an answer or not_in_filing |
| page recall | a labelled PDF page is among the pages sent to extraction; `ranked first`: triage's top page is a labelled page | answers labelled `pdf` with a page |
| extraction | the expected strings are in the text Docling returned for the labelled page | only where that page was extracted, so it measures OCR + Docling, not page choice |
| status / values | the verdict equals the label / every expected string is in the answer (text and evidence lines, letters and digits only) | all / those with expected strings |
| **correct** (end to end) | the verdict is right and the strings are present, **or** the LLM judge says the answer states the same fact | all |
| citation | a verified citation of a labelled filing (and, for a page citation, a labelled page), or of a register | answered and not_in_filing labels |
| refusal | an unanswerable question ends in exactly the labelled status | the 14 unanswerable |
| false refusal | an answerable question is not declined as `not_answerable`/`refused` | the 98 answered labels |

A question **passes** when `correct` and `citation` both hold. For a question that fails, `failure_stage` names the first stage that failed in pipeline order (planner, route, selection, page_selection, extraction, answer, citation); that is the table 8.4 needs. Latency (median, p90, per step), tokens, price where LiteLLM has one (it has none for the Groq models, so `priced_calls` says how many calls the cost covers) and the number of times the models were busy are in the summary. The summary also breaks the pass rate down by question type, expected method and split, and counts `hallucinated`: an unanswerable question that got an answer.

**Choices made while testing (each is a decision about what to count):**
- **The answer is its text and its evidence lines.** A register answer for "who were the directors" is "12 officers in office: 11 directors, 1 secretary." with the names in the evidence lines under it; the first smoke run scored it wrong because only the first line was read.
- **For a question that must be declined, `not_answerable` (the planner declines) and `refused` (the router declines) both count as correct end to end,** because the reader sees the same thing. `status` and `refusal` still ask for the exact label, so the strict number is reported beside it. A smoke case ("what other companies does the chairman direct?", labelled `refused`) was declined by the planner instead.
- **The judge is a model and is only asked when the verdict is right and the strings are missing** ("4 March 2019" for "2019-03-04"); it never turns a wrong verdict right. Its verdict is stored per case. Trust it only as far as it agrees with a person: `spot-check` writes 30 cases (up to half of them automatic failures, as many as the run has, the rest passes; shuffled, with the automatic verdict in the file) for a person to mark `human_correct`, and `--score` reports agreement. One set of 30 has been labelled (see "Human spot-check" under the `test` run).
- The period check is derived from the question text (one 4-digit year, or the word now/current), not hand-labelled per case; it says nothing about questions that fix no period.
- A right answer from a different filing than the labelled one (the neighbouring year's comparative column) is `correct` but fails `citation`, so it does not pass: the label says where the answer is.

**Caveats (read before quoting anything from a run):**
- Every label was made by a model reading page images, and a person has checked only 20 of 112 (see 8.1); a metric can only be as right as the label.
- Register labels were read on 2026-11-23 and drift; the register cases test the router's logic.
- `expected_values` cannot check a sign, or that a list contains *only* the right people.
- Each run is one sample at a temperature the providers choose; Gemini model names are not pinned, so a later run may use a different model. Groq is the first model and falls back to Gemini when rate limited; the mix is in the summary (`llm.models`).
- The planner and triage were tuned on `dev` cases only. Quote `--split test` for anything held out; quote `dev` as "tuned on".
- LangSmith: the run is logged by replaying the recorded outputs as an experiment over a `corpgraph-eval` dataset (one example per question; it includes the expected answers, which for two listed-company boards name public directors). The model calls themselves are traced into the `corpgraph` project, grouped per question. On the smoke experiment the per-case scores were read back through the API and match the local file; LangSmith's own averages over the applicable cases equal the local rates.
- Observed in the 10-case smoke run (not a result, not saved): a status question ("When was the company incorporated?") gets the answer line "SKY UK LIMITED: status active." with the incorporation date only in the evidence lines. The router's answer line for a status question without a period does not state the thing asked, which is a candidate for 8.4.

## 8.3 Triage ablation

**Script:** `python -m corpgraph.evals.ablation` (live: Companies House, models, OCR, Docling; saved work under `.cache/ablation/`).

**Result file:** `results/ablation-20261202-234852.json` (all 66 questions scored for every method). The answers were collected over several days because of free model quotas. Of the 192 saved answers, 171 are from Groq `gpt-oss-120b` and 21 from Gemini `gemini-3.5-flash`, the fallback when Groq is rate limited; all of Gemini's are on `test` (see below). The 9 judge verdicts are all from `gpt-oss-120b`.

**What is compared.** The 66 questions whose label says "answered" and names a filing and PDF page: 19 `dev` (10 filings, 204 pages) and 47 `test` (11 filings, 436 pages). The labelled filing is **given**, so this measures page choice and what follows from it, not filing selection. **All 21 filings are scans with no bookmarks.**

| Method | What it does |
|---|---|
| `full` | Docling on every page, then triage's keyword score on Docling's text picks the top 3 pages and their neighbours |
| `outline` | triage's contents/bookmark strategy alone |
| `text_layer` | keyword scan of pages with a text layer, alone |
| `fast_ocr` | low-resolution OCR keyword scan, alone |
| `chain` | the pipeline's current default: `outline`, then `text_layer`, then `fast_ocr` |
| `labelled` | the labelled pages and their neighbours; a ceiling for the later steps, not a strategy |

**Processing time** = the method's triage OCR seconds + Docling seconds on the pages it sends on (`full`: Docling on the whole filing). Model loading and model calls are not in it. Each page is OCR'd for triage once and every method is charged the time recorded then; Docling is run from an empty page cache for each distinct set of pages. One laptop, CPU only.

**Rule for the default, written before any result and applied to `dev` only:** keep the methods within 1 question of the best page recall; of those, within 1 of the most correct answers; of those, the one with the lowest median processing time. `test` is reported, not used to choose.

### `dev` (19 questions)

| Method | Page recall | Labelled page ranked first | Correct | Wrong shown as answered | Correct and cited | Median processing time | Median pages OCR'd by triage | Median pages through Docling |
|---|---|---|---|---|---|---|---|---|
| `full` | 19/19 | 16/19 | 19/19 | 0 | 18/19 | 131 s | 0 | 15 |
| `outline` | 7/19 | 5/19 | 7/19 | 0 | 7/19 | 35.3 s | 5 | 3 |
| `text_layer` | 0/19 | 0/19 | 0/19 | 0 | 0/19 | 0 s | 0 | 0 |
| **`fast_ocr`** | **19/19** | 17/19 | **19/19** | 0 | 19/19 | **60.4 s** | 5 | 5 |
| `chain` | 17/19 | 15/19 | 17/19 | 0 | 17/19 | 48.3 s | 5 | 3 |
| `labelled` | 19/19 | 19/19 | 19/19 | 0 | 19/19 | - | 0 | 3 |

**The rule picks `fast_ocr`.** `full` and `fast_ocr` have the best recall (19/19). `chain`, at 17/19, is one question outside the allowance. Both remaining methods answered 19/19 and `fast_ocr` has the lower median (60.4 s against 131 s). All answers came from one model (`gpt-oss-120b` on Groq), and identical evidence for a question was sent only once.

**How strong that is:** not very, on `dev` alone. `chain` falls out by one question, and both of its `dev` misses are the same filing (Fidessa's 2018 accounts) with the same cause. It was also faster than `fast_ocr` (48.3 s against 60.4 s, a gap smaller than the timing variation below). `test`, not used to choose, points the same way.

### `test` (47 questions)

| Method | Page recall | Labelled page ranked first | Correct | Wrong shown as answered | Correct and cited | Median processing time | Median pages OCR'd by triage | Median pages through Docling |
|---|---|---|---|---|---|---|---|---|
| `full` | 45/47 | 36/47 | 43/47 | 0 | 41/47 | 356.3 s | 0 | 42 |
| `outline` | 7/47 | 3/47 | 9/47 | 3 | 7/47 | 47.7 s | 6 | 0 |
| `text_layer` | 0/47 | 0/47 | 0/47 | 0 | 0/47 | 0 s | 0 | 0 |
| `fast_ocr` | 45/47 | 39/47 | 42/47 | 1 | 42/47 | 145.6 s | 2 | 3 |
| `chain` | 37/47 | 29/47 | 35/47 | 3 | 34/47 | 131.6 s | 10 | 4 |
| `labelled` | 47/47 | 47/47 | 45/47 | 1 | 45/47 | - | 0 | 3 |

A method that finds no page runs no Docling, so a low time can mean it did nothing. `fast_ocr` stops at the first page with a strong keyword match (and reads from the back for ownership questions), which is why its median number of pages read in full is small; on long filings it also reads many page title strips. `outline` has 9 correct against 7 pages found because two ownership answers (Jaguar Land Rover 2014, Boots 2015) were correct from a page other than the labelled one; they do not count as cited.

**Reading the answers:**
- **`fast_ocr` against `full`:** 42 against 43 correct. They differ on 5 questions (`full` alone right on 3, `fast_ocr` alone on 2), so this set shows no difference in correctness between them (95% intervals 77-95% and 80-97%).
- **`fast_ocr` against `chain`:** `fast_ocr` was right on 7 questions that `chain` got wrong, and `chain` on none that `fast_ocr` got wrong. The 7 come from only 3 filings (Jaguar Land Rover 2014, Boots 2015, Asda 2017), and questions on one filing are not independent. Two of `chain`'s 3 wrong answers shown as answered follow from its page choice (a wrong parent company for Boots and for Asda).
- **The answer step is not perfect with the right page:** `labelled` got 45/47. For Vodafone's 2013 turnover the model gave "£2.3 million", the number in the note-reference column, with a citation that passed the quote check; this is also `fast_ocr`'s one wrong answer shown as answered. For Vodafone's ultimate parent the answer named the right company, but its quote had "..." in the middle, could not be found on the page, and so was marked unverified (also seen on Sky's). `fast_ocr`'s other misses: Sky's ultimate parent (that unverified quote) and Argos's two ownership questions (no page found).
- **Mixed models:** 25 of the method-and-question results on `test` rest on a Gemini answer, unevenly: 13 for `full`, 3 for `fast_ocr`, 4 for `chain`, 2 for `outline`, 3 for `labelled`. So the one-question gap between `full` and `fast_ocr` is not a controlled comparison.

### Total time when results are reused

The medians are the cost of **one question on a filing not read before**. `full` reads a filing once for every later question on it, while a triage method repeats its work for each different thing asked. Total seconds, counting `full` once per filing and a triage method once per (filing, thing asked):

| Questions | `full` | `fast_ocr` | `chain` |
|---|---|---|---|
| `dev` | 2656 s (10 filings) | 2070 s (19 runs) | 1936 s |
| `test` | 4593 s (11 filings) | 7421 s (46 runs) | 7060 s |
| all | 7249 s (21 filings) | 9491 s (65 runs) | 8996 s |

So **`fast_ocr` answers a first question sooner, but with about three different things asked per filing, reading every filing in full once took less time in total** on this set. On `dev`, with about two, `fast_ocr` still took less. The triage totals charge every run its Docling pages from an empty cache; the app caches Docling pages, so it would pay less for pages two questions share. It does not save triage OCR.

### Timing variation

Each time above is a single measurement. Two whole-filing Docling runs were repeated after the Docling stage:

| Filing | First run | Repeat |
|---|---|---|
| 39 pages | 817 s | 781 s (4% faster) |
| 42 pages | 354 s | 505 s (43% slower) |

The cause of the second difference is unknown, and two repeats do not measure the spread. The first-question gap between `full` and `fast_ocr` (2.2x on `dev`, 2.4x on `test`) is much larger than this; the gap between `fast_ocr` and `chain` and the difference in totals over all questions (31% more for `fast_ocr`) are not.

### Where pages were missed

All 12 `chain` misses (66 questions), from the saved triage notes:

| Cause | Misses | What happens |
|---|---|---|
| "Notes" is the last contents entry and gives no end page | 5 (2 `dev`, 3 `test`) | the code assumes the section is 10 pages (`LAST_SECTION_PAGES`); the parent-company note is after that, and `fast_ocr`, limited to the section, accepts an earlier page |
| The contents entry is matched to the auditor's report | 5 (`test`) | the printed-to-PDF page offset is found by looking for the section title in a page's first lines, and the report's first lines name the statements; `outline` is confident, so the chain stops. For Jaguar Land Rover it matched PDF page 10; the income statement is on 12 |
| Contents page numbers not matched, and no keyword found by fast OCR | 2 (`test`, Argos ownership) | `fast_ocr` alone misses these too; Docling's text of the page did match |

This confirms the cause suspected in 8.2. In all seven filings where `outline` reported a 10-page section for an ownership question, "Notes" was the last contents entry with no end page. `outline` alone also misses ownership questions by design when the only matching entry is the whole "Notes" section: it sends the section's first pages. `fast_ocr` alone found the labelled page in 10 of the 12 `chain` misses. `full`'s two misses (Argos figures) are its keyword ranking placing the statement page sixth.

### What this does not show

- **Digital PDFs, mixed PDFs and bookmarks are not tested.** `fast_ocr` reads only image-only pages, so on its own it **finds nothing in a fully digital PDF**; `text_layer`'s 0 here means there was nothing for it to read, not that it is bad. The result is about scanned filings without bookmarks.
- **Long annual reports are not tested.** The 21 filings have 7 to 66 pages. In 6.2, on one 236-page scan (which triage had been tuned on), finding the section from the contents page took a turnover question 48.8 s, against 633 s without it.
- On a pure scan, a chain of `text_layer` then `fast_ocr` chooses the same pages at the same cost as `fast_ocr` alone, because `text_layer` has nothing to read.
- The labelled filing is given, only some labels have been checked by a person (8.1), `dev` is 19 questions on 10 filings (7 of them under 20 pages), and questions on one filing are not independent.
- The `test` misses were read in detail to find the causes above, as the 8.2 failures already were. A fix tuned on `dev` can be made, but a better `test` score afterwards is not a held-out result.

### The change made to the app (2026-12-03)

The app still runs a chain, but `outline` now uses a printed contents page **only in documents of more than 100 pages**. Bookmarks are used at any length, as before, and a contents page that has a text layer is still never scored as an answer page. So on a scan of 100 pages or fewer without bookmarks the app now does what `fast_ocr` did.

- **Why not remove the contents page altogether:** the result above comes from filings of 7 to 66 pages, and on the one long report measured (6.2, 236 pages) the contents page saved about ten minutes. **The 100-page line is a judgement made after seeing these results**: nothing between 66 and 236 pages was measured, and the 236-page report is a single document that triage was tuned on.
- **Check on the 66 questions:** the new default, run with the saved OCR text, chose the same pages and OCR'd the same number of pages as `fast_ocr` on 66 of 66 (64 labelled pages found). It is a check that the code does what was measured, not a new result.
- **Check on the 6.2 replay** (offline, 12 cases): 12/12 found and 11 ranked first, as before. The six cases on the 236-page report are unchanged. The six on the 39-page filing now go through `fast_ocr` and read more pages: all 39 for turnover, against 4 before.
- **Not tested:** bookmarks, and contents pages in digital PDFs of 100 pages or fewer, which are no longer used to find a section.
- **Which code each number belongs to:** the tables above, and the 8.2 end-to-end run, used the earlier chain (triage code at commit `e939a65`). Running the ablation now would give different `outline` and `chain` rows. The end-to-end `test` run has not been repeated with the new default.

### Running it

```
python -m corpgraph.evals.ablation --plans results/eval-20261130-132406.json   # everything; hours of OCR and Docling
python -m corpgraph.evals.ablation --phases answers,report                     # continue the answers after a quota stop
```

Every stage saves each result as it finishes, so a stopped run continues. The report in `results/` has no page text.
