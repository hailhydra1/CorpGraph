import { humanise } from "../format";

const CLOSED = new Set(["dissolved", "closed", "converted-closed", "removed"]);
const TROUBLED = new Set([
  "liquidation",
  "administration",
  "receivership",
  "voluntary-arrangement",
  "insolvency-proceedings",
]);

/** Company status as a coloured pill: green for active, amber for insolvency, grey for closed. */
export function StatusBadge({ status }: { status: string | null }) {
  if (!status) return null;
  const tone = status === "active" ? "ok" : TROUBLED.has(status) ? "warn" : CLOSED.has(status) ? "muted" : "info";
  return <span className={`badge badge-${tone}`}>{humanise(status)}</span>;
}
