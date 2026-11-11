# EVALS

Every number quoted in the README or on a resume comes from a run recorded here, produced by a script in this repo.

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
- **Not a correctness result.** Triage chose pages 6-8 and 16-20, which are the strategic report (KPIs, business model); only pages 7 and 19 mention revenue, and no page read was the group income statement. I did not locate the statement's page, so I cannot say what the right pages were, but the answer to "what was turnover" probably was not extracted. Page recall on real filings is what 8.2/8.3 measure.
- The comparison reads pages 1:1; the full run's per-page markdown export in our wrapper added about 5 minutes (295 s) on top of Docling's conversion.
