import type { SseEvent } from "./sse";
import type { Answer, PipelineEvent } from "./types";

/** One line of the live progress list. `at` is seconds since the question was sent. */
export interface StepLine {
  step: PipelineEvent["step"];
  message: string;
  data: Record<string, unknown>;
  at: number;
}

export interface AskState {
  status: "idle" | "running" | "done" | "failed";
  steps: StepLine[];
  answer: Answer | null;
  error: string | null;
}

export const initialAsk: AskState = { status: "idle", steps: [], answer: null, error: null };

export type AskAction =
  | { type: "start" }
  | { type: "sse"; event: SseEvent; at: number }
  // The stream ended (or the request failed outside the stream).
  | { type: "closed"; error?: string }
  | { type: "stopped" };

const CLOSED_EARLY = "The connection closed before an answer arrived.";

/** What the pipeline reports so far, and what it ended with. */
export function askReducer(state: AskState, action: AskAction): AskState {
  switch (action.type) {
    case "start":
      return { status: "running", steps: [], answer: null, error: null };
    case "stopped":
      return state.status === "running" ? { ...state, status: "idle", error: null } : state;
    case "closed":
      if (state.status !== "running") return state;
      return { ...state, status: "failed", error: action.error ?? CLOSED_EARLY };
    case "sse": {
      // Events that arrive after the run has ended (or before it began) are ignored.
      if (state.status !== "running") return state;
      const parsed = parse(action.event);
      if (!parsed) return state;
      if (parsed.kind === "answer") return { ...state, status: "done", answer: parsed.answer };
      if (parsed.kind === "error") return { ...state, status: "failed", error: parsed.detail };
      const event = parsed.event;
      if (event.step === "done") return state; // the answer event follows
      const last = state.steps[state.steps.length - 1];
      // One line per step: its start, its progress and its result update the same line. A step
      // about another filing (the second one read) is a line of its own.
      const filing = event.data.transaction_id;
      if (last && last.step === event.step && (filing === undefined || filing === last.data.transaction_id)) {
        const merged: StepLine = { ...event, data: { ...last.data, ...event.data }, at: last.at };
        return { ...state, steps: [...state.steps.slice(0, -1), merged] };
      }
      const line: StepLine = { ...event, at: action.at };
      return { ...state, steps: [...state.steps, line] };
    }
  }
}

type Parsed =
  | { kind: "step"; event: PipelineEvent }
  | { kind: "answer"; answer: Answer }
  | { kind: "error"; detail: string };

function parse(event: SseEvent): Parsed | null {
  let body: unknown;
  try {
    body = JSON.parse(event.data);
  } catch {
    return null;
  }
  if (typeof body !== "object" || body === null) return null;
  if (event.event === "step") return { kind: "step", event: body as PipelineEvent };
  if (event.event === "answer") return { kind: "answer", answer: body as Answer };
  if (event.event === "error") {
    const detail = (body as { detail?: unknown }).detail;
    return { kind: "error", detail: typeof detail === "string" ? detail : "The question failed." };
  }
  return null;
}
