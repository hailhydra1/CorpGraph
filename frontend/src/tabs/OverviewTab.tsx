import { formatDate, humanise } from "../format";
import type { Address, CompanySnapshot } from "../types";

function addressLine(address: Address): string {
  return [
    address.care_of,
    address.po_box && `PO Box ${address.po_box}`,
    address.premises,
    address.address_line_1,
    address.address_line_2,
    address.locality,
    address.region,
    address.postal_code,
    address.country,
  ]
    .filter(Boolean)
    .join(", ");
}

function Due({ date, overdue }: { date: string | null; overdue: boolean | null }) {
  return (
    <>
      {formatDate(date)} {overdue && <span className="badge badge-warn">Overdue</span>}
    </>
  );
}

export function OverviewTab({ snapshot }: { snapshot: CompanySnapshot }) {
  const { profile, registered_office, previous_names, charges, insolvency_cases } = snapshot;
  const accounts = profile.accounts;
  const confirmation = profile.confirmation_statement;

  return (
    <div className="overview">
      <dl className="facts">
        <dt>Status</dt>
        <dd>
          {humanise(profile.status)}
          {profile.status_detail && ` (${humanise(profile.status_detail)})`}
        </dd>
        <dt>Type</dt>
        <dd>
          {humanise(profile.company_type)}
          {profile.subtype && ` · ${humanise(profile.subtype)}`}
        </dd>
        <dt>Incorporated</dt>
        <dd>{formatDate(profile.date_of_creation)}</dd>
        {profile.date_of_cessation && (
          <>
            <dt>Ceased</dt>
            <dd>{formatDate(profile.date_of_cessation)}</dd>
          </>
        )}
        <dt>Registered office</dt>
        <dd>{registered_office ? addressLine(registered_office) : "—"}</dd>
        <dt>SIC codes</dt>
        <dd>{profile.sic_codes.length ? profile.sic_codes.join(", ") : "—"}</dd>
        {accounts && (
          <>
            <dt>Last accounts</dt>
            <dd>
              {accounts.last_period_end
                ? `made up to ${formatDate(accounts.last_period_end)}${accounts.last_type ? ` (${accounts.last_type})` : ""}`
                : "—"}
            </dd>
            <dt>Next accounts due</dt>
            <dd>
              <Due date={accounts.next_due} overdue={accounts.overdue} />
            </dd>
          </>
        )}
        {confirmation && (
          <>
            <dt>Last confirmation statement</dt>
            <dd>{formatDate(confirmation.last_made_up_to)}</dd>
            <dt>Next confirmation statement due</dt>
            <dd>
              <Due date={confirmation.next_due} overdue={confirmation.overdue} />
            </dd>
          </>
        )}
      </dl>

      {previous_names.length > 0 && (
        <>
          <h2>Previous names</h2>
          <table>
            <thead>
              <tr>
                <th>Name</th>
                <th>From</th>
                <th>To</th>
              </tr>
            </thead>
            <tbody>
              {previous_names.map((p, i) => (
                <tr key={i}>
                  <td>{p.name}</td>
                  <td>{formatDate(p.effective_from)}</td>
                  <td>{formatDate(p.ceased_on)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}

      {(snapshot.insolvency_status.length > 0 || insolvency_cases.length > 0) && (
        <>
          <h2>Insolvency</h2>
          {snapshot.insolvency_status.length > 0 && (
            <p>Status: {snapshot.insolvency_status.map(humanise).join(", ")}</p>
          )}
          {insolvency_cases.map((c, i) => (
            <div key={i} className="block">
              <strong>{humanise(c.type)}</strong>
              {c.number && ` · case ${c.number}`}
              <ul>
                {c.dates.map((d, j) => (
                  <li key={j}>
                    {humanise(d.type)}: {formatDate(d.date)}
                  </li>
                ))}
                {c.practitioners.map((p, j) => (
                  <li key={`p${j}`}>
                    Practitioner: {p.name}
                    {p.role && ` (${humanise(p.role)})`}
                    {p.appointed_on && `, appointed ${formatDate(p.appointed_on)}`}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </>
      )}

      <h2>Charges ({charges.length})</h2>
      {charges.length === 0 ? (
        <p className="muted">No charges registered.</p>
      ) : (
        <table>
          <thead>
            <tr>
              <th>Status</th>
              <th>Created</th>
              <th>Satisfied</th>
              <th>Classification</th>
              <th>Persons entitled</th>
            </tr>
          </thead>
          <tbody>
            {charges.map((c, i) => (
              <tr key={c.charge_code ?? c.charge_number ?? i}>
                <td>{humanise(c.status)}</td>
                <td>{formatDate(c.created_on)}</td>
                <td>{formatDate(c.satisfied_on)}</td>
                <td>{c.classification ?? "—"}</td>
                <td>{c.persons_entitled.join("; ") || "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
