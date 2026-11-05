import { useState } from "react";

import { formatDate, humanise } from "../format";
import type { CompanySnapshot, Officer } from "../types";

type Show = "current" | "former" | "all";

/**
 * Companies House leaves `resigned_on` empty for the officers of a dissolved company, so for
 * those there is no "current" list: showing them as current would be wrong.
 */
function isCurrent(officer: Officer, companyEnded: boolean): boolean {
  return !companyEnded && officer.resigned_on === null;
}

export function OfficersTab({ snapshot }: { snapshot: CompanySnapshot }) {
  const { profile, officers } = snapshot;
  const companyEnded = profile.status === "dissolved" || !!profile.date_of_cessation;
  const [show, setShow] = useState<Show>(companyEnded ? "all" : "current");

  const current = officers.filter((o) => isCurrent(o, companyEnded));
  const former = officers.filter((o) => !isCurrent(o, companyEnded));
  const rows = show === "current" ? current : show === "former" ? former : officers;

  return (
    <div>
      <div className="toolbar">
        {(["current", "former", "all"] as const).map((option) => (
          <label key={option}>
            <input type="radio" checked={show === option} onChange={() => setShow(option)} />
            {humanise(option)} (
            {option === "current" ? current.length : option === "former" ? former.length : officers.length})
          </label>
        ))}
      </div>
      {companyEnded && (
        <p className="notice">
          This company no longer exists, and Companies House records no resignation dates for the
          officers of a dissolved company.
        </p>
      )}
      {rows.length === 0 ? (
        <p className="muted">No officers to show.</p>
      ) : (
        <table>
          <thead>
            <tr>
              <th>Name</th>
              <th>Role</th>
              <th>Appointed</th>
              <th>Resigned</th>
              <th>Nationality</th>
              <th>Country of residence</th>
              <th>Occupation</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((o, i) => (
              <tr key={i}>
                <td>{o.name}</td>
                <td>{humanise(o.role)}</td>
                <td>
                  {o.appointed_on
                    ? formatDate(o.appointed_on)
                    : o.appointed_before
                      ? `before ${formatDate(o.appointed_before)}`
                      : "—"}
                </td>
                <td>{formatDate(o.resigned_on)}</td>
                <td>{o.nationality ?? "—"}</td>
                <td>{o.country_of_residence ?? "—"}</td>
                <td>{o.occupation ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
