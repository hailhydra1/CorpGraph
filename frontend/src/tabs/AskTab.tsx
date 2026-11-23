import { useEffect, useReducer, useRef, useState } from "react";

import { api } from "../api";
import { askReducer, initialAsk, type StepLine } from "../askState";
import { PdfViewer } from "../components/PdfViewer";
import type { Answer, AnswerStatus, Citation, PipelineStep } from "../types";

const EXAMPLES = [
  "Who were the directors on 1 March 2014?",
  "What was the turnover in 2024?",
  "Who was the ultimate parent company in 2012?",
  "How many people did the company employ on average in 2023?",
];

const STEP_LABELS: Record<PipelineStep, string> = {
  plan: "Understand the question",
  route: "Check the registers",
  select: "Choose filings",
  figures: "Read tagged figures",
  triage: "Find the pages",
  extract: "Read the pages",
  answer: "Write the answer",
  done: "Done",
};

const STATUS_TEXT: Record<AnswerStatus, { label: string; tone: string }> = {
  answered: { label: "Answered", tone: "ok" },
  not_in_filing: { label: "Not in the filing", tone: "info" },
  not_found: { label: "Not found in the filings read", tone: "warn" },
  unverified: { label: "Unverified: a lead, not an answer", tone: "warn" },
  not_answerable: { label: "Cannot be answered from UK filings", tone: "muted" },
  refused: { label: "Declined", tone: "muted" },
};

/** Where a citation opens in the PDF viewer. */
interface Viewing {
  transactionId: string;
  page: number;
}

export function AskTab({ number }: { number: string }) {
  const [state, dispatch] = useReducer(askReducer, initialAsk);
  const [question, setQuestion] = useState("");
  const [viewing, setViewing] = useState<Viewing | null>(null);
  const abort = useRef<AbortController | null>(null);
  const started = useRef(0);

  // Leaving the tab (or the company) stops the question: the server cancels the work when the
  // connection closes.
  useEffect(() => () => abort.current?.abort(), []);

  async function submit(text: string) {
    const trimmed = text.trim();
    if (!trimmed || state.status === "running") return;
    abort.current?.abort();
    const controller = new AbortController();
    abort.current = controller;
    started.current = performance.now();
    setViewing(null);
    dispatch({ type: "start" });
    try {
      await api.ask(
        number,
        trimmed,
        (event) =>
          // A superseded or stopped run must not write into the next one.
          !controller.signal.aborted &&
          dispatch({ type: "sse", event, at: (performance.now() - started.current) / 1000 }),
        controller.signal,
      );
      if (!controller.signal.aborted) dispatch({ type: "closed" });
    } catch (e) {
      if (controller.signal.aborted) return;
      dispatch({ type: "closed", error: e instanceof Error ? e.message : String(e) });
    }
  }

  function stop() {
    abort.current?.abort();
    dispatch({ type: "stopped" });
  }

  const running = state.status === "running";

  return (
    <div className={viewing ? "split" : undefined}>
      <div className="ask">
        <form
          className="ask-form"
          onSubmit={(e) => {
            e.preventDefault();
            void submit(question);
          }}
        >
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask about this company's history, e.g. “Who was the ultimate parent in 2012?”"
            maxLength={500}
            aria-label="Question"
            disabled={running}
          />
          {running ? (
            // Separate keys: if React reused one <button> for both, the click on Stop would
            // re-render it as type="submit" before the browser finishes the click, and submit the
            // form again, restarting the question.
            <button
              key="stop"
              type="button"
              onClick={(e) => {
                e.preventDefault();
                stop();
              }}
            >
              Stop
            </button>
          ) : (
            <button key="ask" type="submit" disabled={!question.trim()}>
              Ask
            </button>
          )}
        </form>

        {state.status === "idle" && state.steps.length === 0 && (
          <div className="ask-examples">
            <span className="muted">Try:</span>
            {EXAMPLES.map((example) => (
              <button
                key={example}
                type="button"
                className="chip"
                onClick={() => {
                  setQuestion(example);
                  void submit(example);
                }}
              >
                {example}
              </button>
            ))}
          </div>
        )}

        {state.steps.length > 0 && (
          <Steps steps={state.steps} running={running} stopped={state.status === "idle"} />
        )}
        {state.error && <p className="notice error">{state.error}</p>}
        {state.answer && (
          <AnswerCard
            answer={state.answer}
            onOpen={(c) =>
              c.transaction_id && setViewing({ transactionId: c.transaction_id, page: c.page ?? 1 })
            }
            opened={viewing}
          />
        )}
      </div>

      {viewing && (
        <PdfViewer
          // Remount for each citation so the viewer opens at that page.
          key={`${viewing.transactionId}:${viewing.page}`}
          companyNumber={number}
          transactionId={viewing.transactionId}
          initialPage={viewing.page}
          onClose={() => setViewing(null)}
        />
      )}
    </div>
  );
}

function Steps({ steps, running, stopped }: { steps: StepLine[]; running: boolean; stopped: boolean }) {
  return (
    <ol className="steps" aria-label="Progress">
      {steps.map((line, i) => {
        const current = running && i === steps.length - 1;
        const progress = progressText(line);
        // The question was stopped while this step was under way: it did not finish.
        const cut = stopped && i === steps.length - 1;
        return (
          <li key={i} className={current ? "step current" : "step"}>
            <span className="step-mark" aria-hidden>
              {current ? <span className="spinner" /> : cut ? "–" : "✓"}
            </span>
            <span className="step-name">{STEP_LABELS[line.step]}</span>
            <span className="step-message">
              {line.message}
              {progress && <span className="muted"> {progress}</span>}
              {cut && <span className="muted"> (stopped)</span>}
            </span>
            <span className="step-time muted">{line.at.toFixed(1)}s</span>
          </li>
        );
      })}
    </ol>
  );
}

/** "(2 of 3)" for a step that reports its own progress. */
function progressText(line: StepLine): string {
  const { done, total } = line.data as { done?: unknown; total?: unknown };
  return typeof done === "number" && typeof total === "number" && total > 0
    ? `(${done} of ${total})`
    : "";
}

function AnswerCard({
  answer,
  onOpen,
  opened,
}: {
  answer: Answer;
  onOpen: (citation: Citation) => void;
  opened: Viewing | null;
}) {
  const status = STATUS_TEXT[answer.status];
  return (
    <section className="answer" aria-label="Answer">
      <span className={`badge badge-${status.tone}`}>{status.label}</span>
      <p className="answer-text">{answer.text}</p>

      {answer.caveats.length > 0 && (
        <ul className="caveats">
          {answer.caveats.map((c, i) => (
            <li key={i}>{c}</li>
          ))}
        </ul>
      )}

      {answer.facts.length > 0 && (
        <details>
          <summary>Evidence ({answer.facts.length})</summary>
          <ul>
            {answer.facts.map((f, i) => (
              <li key={i}>{f}</li>
            ))}
          </ul>
        </details>
      )}

      {answer.citations.length > 0 && (
        <>
          <h3>Sources</h3>
          <ul className="citations">
            {answer.citations.map((c) => {
              const active =
                opened !== null && c.transaction_id === opened.transactionId && (c.page ?? 1) === opened.page;
              return (
                <li key={c.source_id} className={active ? "citation active" : "citation"}>
                  <div>
                    {c.transaction_id ? (
                      <button type="button" className="link" onClick={() => onOpen(c)}>
                        {c.label}
                        {c.kind === "ixbrl" ? " (open accounts)" : ""}
                      </button>
                    ) : (
                      c.label
                    )}
                    {!c.verified && <span className="badge badge-warn"> not found on the page</span>}
                  </div>
                  {c.quote && <blockquote>{c.quote}</blockquote>}
                </li>
              );
            })}
          </ul>
        </>
      )}

      <p className="muted answer-meta">
        {answer.method && `Source: ${methodText(answer.method)}. `}
        {Object.keys(answer.timings).length > 0 &&
          `Took ${Object.values(answer.timings)
            .reduce((a, b) => a + b, 0)
            .toFixed(1)}s.`}
      </p>
    </section>
  );
}

function methodText(method: NonNullable<Answer["method"]>): string {
  return { register: "Companies House registers", ixbrl: "the accounts' iXBRL tags", pdf: "the filing's pages" }[
    method
  ];
}
