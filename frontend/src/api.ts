import type {
  CompanySnapshot,
  FilingDocument,
  FilingHistory,
  LookupResult,
  OwnershipChain,
} from "./types";
import { readSse, type SseEvent } from "./sse";

// Empty in development (the Vite dev server proxies to the backend); set VITE_API_BASE to point
// a separately hosted frontend at the API.
const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

/** The error for a non-2xx response: FastAPI's `detail` when it sent one. */
async function failure(response: Response): Promise<ApiError> {
  let detail = `Request failed (${response.status})`;
  try {
    const body = await response.json();
    if (typeof body.detail === "string") detail = body.detail;
    else if (Array.isArray(body.detail))
      detail = body.detail.map((d: { msg: string }) => d.msg).join("; ");
  } catch {
    // not JSON: keep the generic message
  }
  return new ApiError(response.status, detail);
}

async function get<T>(path: string, params: Record<string, string | number | undefined> = {}) {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== "") query.set(key, String(value));
  }
  const qs = query.toString();
  let response: Response;
  try {
    response = await fetch(`${BASE}${path}${qs ? `?${qs}` : ""}`);
  } catch {
    throw new ApiError(0, "Cannot reach the CorpGraph API. Is the backend running?");
  }
  if (!response.ok) throw await failure(response);
  return (await response.json()) as T;
}

const enc = encodeURIComponent;

/**
 * Asks a question and calls `onEvent` for each server-sent event as it arrives (steps, then the
 * answer or an error). Resolves when the stream ends; rejects if the request cannot be made or is
 * refused before the stream starts (a bad question is a 422). Aborting `signal` rejects with the
 * browser's AbortError.
 */
async function ask(
  number: string,
  question: string,
  onEvent: (event: SseEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  let response: Response;
  try {
    response = await fetch(`${BASE}/companies/${enc(number)}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ question }),
      signal,
    });
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiError(0, "Cannot reach the CorpGraph API. Is the backend running?");
  }
  if (!response.ok) throw await failure(response);
  if (!response.body) throw new ApiError(0, "This browser cannot read a streamed response.");
  await readSse(response.body, onEvent);
}

export const api = {
  search: (q: string) => get<LookupResult>("/companies/search", { q }),
  snapshot: (number: string) => get<CompanySnapshot>(`/companies/${enc(number)}`),
  ownership: (number: string) => get<OwnershipChain>(`/companies/${enc(number)}/ownership`),
  filings: (number: string, category: string, startIndex: number, pageSize = 25) =>
    get<FilingHistory>(`/companies/${enc(number)}/filings`, {
      category,
      start_index: startIndex,
      items_per_page: pageSize,
    }),
  filing: (number: string, transactionId: string) =>
    get<FilingDocument>(`/filings/${enc(transactionId)}`, { company_number: number }),
  ask,
  documentUrl: (number: string, transactionId: string, format: "pdf" | "xhtml" = "pdf") =>
    `${BASE}/filings/${enc(transactionId)}/document?company_number=${enc(number)}&format=${format}`,
};
