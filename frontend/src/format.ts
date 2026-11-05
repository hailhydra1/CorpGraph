import type { FilingItem } from "./types";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** "2015-03-31" -> "31 Mar 2015". Anything that is not an ISO date is returned unchanged. */
export function formatDate(iso: string | null | undefined): string {
  if (!iso) return "—";
  const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso);
  if (!match) return iso;
  const month = MONTHS[Number(match[2]) - 1];
  return month ? `${Number(match[3])} ${month} ${match[1]}` : iso;
}

/** "total-exemption-full" -> "Total exemption full". Companies House codes are kebab-case. */
export function humanise(code: string | null | undefined): string {
  if (!code) return "—";
  const text = code.replace(/[-_]+/g, " ").trim();
  return text.charAt(0).toUpperCase() + text.slice(1);
}

const CONTROL_PREFIXES: [string, string][] = [
  ["ownership-of-shares", "Shares"],
  ["ownership-of-voting-rights", "Voting rights"],
  ["voting-rights", "Voting rights"],
  ["right-to-appoint-and-remove-directors", "Appoints/removes directors"],
  ["right-to-appoint-and-remove-members", "Appoints/removes members"],
  ["right-to-share-surplus-assets", "Share of surplus assets"],
  ["significant-influence-or-control", "Significant influence or control"],
];

const CONTROL_SUFFIXES: [string, string][] = [
  // Longer suffixes first: the first one the code ends with wins.
  ["-as-trust-limited-liability-partnership", " (as trustee, LLP)"],
  ["-limited-liability-partnership", " (LLP)"],
  ["-as-trust", " (as trustee)"],
  ["-as-firm", " (as firm)"],
  ["-registered-overseas-entity", " (overseas entity)"],
];

/**
 * A Companies House "nature of control" code in short form:
 * "ownership-of-shares-75-to-100-percent" -> "Shares 75–100%".
 * Codes this does not recognise fall back to a plain humanised version, never to a guess.
 */
export function natureOfControl(code: string): string {
  for (const [prefix, label] of CONTROL_PREFIXES) {
    if (!code.startsWith(prefix)) continue;
    let rest = code.slice(prefix.length);
    let suffix = "";
    for (const [tail, text] of CONTROL_SUFFIXES) {
      if (rest.endsWith(tail)) {
        suffix = text;
        rest = rest.slice(0, -tail.length);
        break;
      }
    }
    const range = /^-(\d+)-to-(\d+)-percent$/.exec(rest);
    if (range) return `${label} ${range[1]}–${range[2]}%${suffix}`;
    const above = /^-more-than-25-percent$/.exec(rest);
    if (above) return `${label} over 25%${suffix}`;
    if (rest === "") return `${label}${suffix}`;
    return humanise(code);
  }
  return humanise(code);
}

/** One line for an edge label: every nature of control, short form, joined. */
export function describeControl(codes: string[]): string {
  return codes.length ? codes.map(natureOfControl).join(" · ") : "Control not specified";
}

/** What a filing is, in words: Companies House sends a code, not a sentence. */
export function filingTitle(filing: FilingItem): string {
  if (filing.made_up_date) {
    // The type stays as Companies House spells it ("micro-entity" is the legal term).
    const kind = filing.accounts_type ? ` (${filing.accounts_type})` : "";
    return `Accounts for period ending ${formatDate(filing.made_up_date)}${kind}`;
  }
  if (filing.description === "legacy") {
    const text = filing.description_values.description;
    if (typeof text === "string" && text) return text;
  }
  if (filing.description === "annotation") {
    return filing.annotations[0]?.text ?? "Annotation";
  }
  return humanise(filing.description) === "—" ? filing.type : humanise(filing.description);
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}
