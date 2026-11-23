import { describe, expect, it } from "vitest";

import { readSse, SseParser } from "./sse";

describe("SseParser", () => {
  it("reads an event with a name and data", () => {
    const events = new SseParser().push('event: step\ndata: {"a":1}\n\n');
    expect(events).toEqual([{ event: "step", data: '{"a":1}' }]);
  });

  it("returns several events from one chunk, in order", () => {
    const events = new SseParser().push("event: a\ndata: 1\n\nevent: b\ndata: 2\n\n");
    expect(events.map((e) => e.event)).toEqual(["a", "b"]);
  });

  it("keeps an unfinished event until the rest arrives, wherever the chunk is cut", () => {
    const text = 'event: step\ndata: {"msg":"hello"}\n\nevent: answer\ndata: {}\n\n';
    for (let cut = 1; cut < text.length; cut++) {
      const parser = new SseParser();
      const events = [...parser.push(text.slice(0, cut)), ...parser.push(text.slice(cut))];
      expect(events.map((e) => e.event)).toEqual(["step", "answer"]);
    }
  });

  it("drops keep-alive comments, including a stream of nothing but comments", () => {
    const parser = new SseParser();
    expect(parser.push(": keep-alive\n\n")).toEqual([]);
    expect(parser.push(": keep-alive\n\nevent: x\ndata: 1\n\n")).toEqual([{ event: "x", data: "1" }]);
  });

  it("accepts CRLF line ends, even when the CR and LF arrive in different chunks", () => {
    const parser = new SseParser();
    const events = [...parser.push("event: x\r"), ...parser.push("\ndata: 1\r\n\r\n")];
    expect(events).toEqual([{ event: "x", data: "1" }]);
  });

  it("joins multi-line data with a newline and defaults the event name to 'message'", () => {
    expect(new SseParser().push("data: a\ndata: b\n\n")).toEqual([{ event: "message", data: "a\nb" }]);
  });

  it("keeps a colon inside the data and strips only one leading space", () => {
    expect(new SseParser().push('event: e\ndata:  {"t":"12:30"}\n\n')).toEqual([
      { event: "e", data: ' {"t":"12:30"}' },
    ]);
  });

  it("skips a block with no data", () => {
    expect(new SseParser().push("event: lonely\n\n")).toEqual([]);
  });
});

describe("readSse", () => {
  it("decodes a multi-byte character that is split across two chunks", async () => {
    const bytes = new TextEncoder().encode('event: step\ndata: {"m":"£5"}\n\n');
    const cut = bytes.indexOf(0xc2) + 1; // between the two bytes of the pound sign
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(bytes.slice(0, cut));
        controller.enqueue(bytes.slice(cut));
        controller.close();
      },
    });
    const seen: string[] = [];
    await readSse(body, (e) => seen.push(e.data));
    expect(seen).toEqual(['{"m":"£5"}']);
  });
});
