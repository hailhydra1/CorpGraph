import { describe, expect, it } from "vitest";

import { askReducer, initialAsk, type AskAction, type AskState } from "./askState";

const step = (stepName: string, message: string, data: object = {}, at = 1): AskAction => ({
  type: "sse",
  at,
  event: { event: "step", data: JSON.stringify({ step: stepName, message, data }) },
});

const answer: AskAction = {
  type: "sse",
  at: 9,
  event: { event: "answer", data: JSON.stringify({ status: "answered", text: "12", citations: [] }) },
};

function run(...actions: AskAction[]): AskState {
  return actions.reduce(askReducer, askReducer(initialAsk, { type: "start" }));
}

describe("askReducer", () => {
  it("starts empty and running, clearing the previous question", () => {
    const finished = run(step("plan", "x"), answer);
    const next = askReducer(finished, { type: "start" });
    expect(next).toEqual({ status: "running", steps: [], answer: null, error: null });
  });

  it("lists steps in order with their time", () => {
    const s = run(step("plan", "Reading the question"), step("route", "officers", {}, 2.5));
    expect(s.steps.map((l) => [l.step, l.message, l.at])).toEqual([
      ["plan", "Reading the question", 1],
      ["route", "officers", 2.5],
    ]);
  });

  it("shows a step's start, progress and result on one line", () => {
    const s = run(
      step("plan", "Reading the question"),
      step("plan", "ownership, year", { plan: {} }, 0.9),
      step("extract", "Reading pages 3-5", { transaction_id: "t" }, 2),
      step("extract", "Page 1 of 3", { stage: "convert", done: 1, total: 3 }, 3),
      step("extract", "Page 2 of 3", { stage: "convert", done: 2, total: 3 }, 7),
    );
    expect(s.steps.map((l) => [l.step, l.message])).toEqual([
      ["plan", "ownership, year"],
      ["extract", "Page 2 of 3"],
    ]);
    expect(s.steps[1]?.data).toMatchObject({ done: 2, transaction_id: "t" });
    expect(s.steps[1]?.at).toBe(2); // the time the step began
  });

  it("gives a second filing's step a line of its own", () => {
    const s = run(
      step("triage", "Looking: filing A", { transaction_id: "A" }),
      step("triage", "Pages 3, 4 look relevant", { transaction_id: "A", pages: [3, 4] }),
      step("triage", "Looking: filing B", { transaction_id: "B" }),
      step("triage", "No page looked likely", { transaction_id: "B", pages: [] }),
    );
    expect(s.steps.map((l) => l.message)).toEqual(["Pages 3, 4 look relevant", "No page looked likely"]);
  });

  it("ends with the answer and ignores the 'done' step event", () => {
    const s = run(step("plan", "p"), step("done", "12", { status: "answered" }), answer);
    expect(s.status).toBe("done");
    expect(s.answer?.text).toBe("12");
    expect(s.steps.map((l) => l.step)).toEqual(["plan"]);
  });

  it("ends with the server's message when the run fails", () => {
    const s = run(step("plan", "p"), {
      type: "sse",
      at: 2,
      event: { event: "error", data: JSON.stringify({ status: 503, detail: "Try again soon." }) },
    });
    expect(s).toMatchObject({ status: "failed", error: "Try again soon." });
  });

  it("reports a stream that ends without an answer", () => {
    const s = run(step("plan", "p"), { type: "closed" });
    expect(s.status).toBe("failed");
    expect(s.error).toMatch(/closed before an answer/);
  });

  it("keeps the answer when the stream closes normally after it", () => {
    const s = run(answer, { type: "closed" });
    expect(s.status).toBe("done");
    expect(s.error).toBeNull();
  });

  it("returns to idle without an error when the user stops it", () => {
    expect(run(step("plan", "p"), { type: "stopped" })).toMatchObject({ status: "idle", error: null });
  });

  it("ignores events that are not JSON, not objects or of an unknown kind", () => {
    const bad = (event: string, data: string): AskAction => ({ type: "sse", at: 1, event: { event, data } });
    const s = run(bad("step", "{oops"), bad("step", "42"), bad("mystery", "{}"));
    expect(s.steps).toEqual([]);
    expect(s.status).toBe("running");
  });

  it("ignores events that arrive when no question is running", () => {
    expect(askReducer(initialAsk, step("plan", "late"))).toBe(initialAsk);
  });
});
