import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";

import { api } from "../api";
import { PdfViewer } from "../components/PdfViewer";
import { filingTitle, formatDate, humanise } from "../format";
import type { FilingItem } from "../types";

const PAGE_SIZE = 25;

// Companies House's documented categories plus the ones its live API also sends.
const CATEGORIES = [
  "accounts",
  "confirmation-statement",
  "annual-return",
  "officers",
  "persons-with-significant-control",
  "address",
  "capital",
  "change-of-name",
  "incorporation",
  "mortgage",
  "resolution",
  "insolvency",
  "liquidation",
  "gazette",
  "dissolution",
  "miscellaneous",
];

interface Listing {
  items: FilingItem[];
  total: number;
  loading: boolean;
  error: string | null;
}

export function FilingsTab({ number }: { number: string }) {
  // The category, open filing and page live in the URL, so a view can be linked and survives a
  // reload.
  const [params, setParams] = useSearchParams();
  const category = params.get("category") ?? "";
  const open = params.get("filing");
  const page = Math.max(1, Number(params.get("page")) || 1);

  const [listing, setListing] = useState<Listing>({ items: [], total: 0, loading: true, error: null });
  const currentKey = useRef("");
  currentKey.current = `${number}|${category}`;

  function update(changes: Record<string, string | null>) {
    const next = new URLSearchParams(params);
    for (const [key, value] of Object.entries(changes)) {
      if (value === null || value === "") next.delete(key);
      else next.set(key, value);
    }
    setParams(next, { replace: true });
  }

  // Appends the next page. If the company or category changed while it was in flight, the result
  // belongs to a list that is gone and is dropped.
  async function loadMore() {
    const key = `${number}|${category}`;
    setListing((l) => ({ ...l, loading: true, error: null }));
    try {
      const result = await api.filings(number, category, listing.items.length, PAGE_SIZE);
      if (key !== currentKey.current) return;
      setListing((l) => ({
        items: [...l.items, ...result.items],
        total: result.total_count,
        loading: false,
        error: null,
      }));
    } catch (e) {
      if (key !== currentKey.current) return;
      setListing((l) => ({ ...l, loading: false, error: e instanceof Error ? e.message : String(e) }));
    }
  }

  // Start again from the first page whenever the company or category changes. The flag drops the
  // first page's result if the user has already moved on.
  useEffect(() => {
    let current = true;
    setListing({ items: [], total: 0, loading: true, error: null });
    api.filings(number, category, 0, PAGE_SIZE).then(
      (result) =>
        current &&
        setListing({ items: result.items, total: result.total_count, loading: false, error: null }),
      (e: unknown) =>
        current &&
        setListing({ items: [], total: 0, loading: false, error: e instanceof Error ? e.message : String(e) }),
    );
    return () => {
      current = false;
    };
  }, [number, category]);

  const more = listing.total - listing.items.length;

  return (
    <div className={open ? "split" : undefined}>
      <div className="filings">
        <div className="toolbar">
          <label>
            Category{" "}
            <select value={category} onChange={(e) => update({ category: e.target.value, filing: null, page: null })}>
              <option value="">All filings</option>
              {CATEGORIES.map((c) => (
                <option key={c} value={c}>
                  {humanise(c)}
                </option>
              ))}
            </select>
          </label>
          {!listing.error && (
            <span className="muted">
              {listing.items.length} of {listing.total} shown
            </span>
          )}
        </div>

        {listing.error && <p className="notice error">{listing.error}</p>}
        {!listing.error && !listing.loading && listing.items.length === 0 && (
          <p className="muted">No filings{category ? " in this category" : ""}.</p>
        )}

        <table>
          <thead>
            <tr>
              <th>Filed</th>
              <th>Category</th>
              <th>Description</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {listing.items.map((filing) => (
              <tr key={filing.transaction_id} className={filing.transaction_id === open ? "selected" : undefined}>
                <td className="nowrap">{formatDate(filing.date)}</td>
                <td>{humanise(filing.category)}</td>
                <td>
                  {filingTitle(filing)}
                  <div className="muted">
                    {filing.type}
                    {filing.pages != null && ` · ${filing.pages} pages`}
                    {filing.paper_filed && " · paper filing"}
                  </div>
                </td>
                <td className="nowrap">
                  {filing.has_document ? (
                    <button onClick={() => update({ filing: filing.transaction_id, page: null })}>View</button>
                  ) : (
                    <span className="muted">no document</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>

        {listing.loading && <p className="notice">Loading filings…</p>}
        {!listing.loading && more > 0 && (
          <button className="more" onClick={loadMore}>
            Show more ({more} remaining)
          </button>
        )}
      </div>

      {open && (
        <PdfViewer
          key={open}
          companyNumber={number}
          transactionId={open}
          initialPage={page}
          onPageChange={(p) => update({ page: p === 1 ? null : String(p) })}
          onClose={() => update({ filing: null, page: null })}
        />
      )}
    </div>
  );
}
