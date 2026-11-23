import { NavLink, useParams } from "react-router-dom";

import { api } from "../api";
import { Async } from "../components/Async";
import { StatusBadge } from "../components/StatusBadge";
import { humanise } from "../format";
import { useAsync } from "../hooks";
import { AskTab } from "../tabs/AskTab";
import { FilingsTab } from "../tabs/FilingsTab";
import { OfficersTab } from "../tabs/OfficersTab";
import { OverviewTab } from "../tabs/OverviewTab";
import { OwnershipTab } from "../tabs/OwnershipTab";

const TABS = [
  { path: "overview", label: "Overview" },
  { path: "officers", label: "Officers" },
  { path: "ownership", label: "Ownership" },
  { path: "filings", label: "Filings" },
  { path: "ask", label: "Ask" },
] as const;

export function CompanyPage() {
  const { number = "", tab = "overview" } = useParams();
  const snapshot = useAsync(() => api.snapshot(number), number);

  return (
    <section>
      <Async state={snapshot} what="company">
        {(data) => (
          <>
            <div className="company-head">
              <h1>{data.profile.name}</h1>
              <div className="muted">
                <StatusBadge status={data.profile.status} /> {data.profile.company_number}
                {data.profile.company_type && ` · ${humanise(data.profile.company_type)}`}
              </div>
            </div>
            <nav className="tabs">
              {TABS.map((t) => (
                <NavLink key={t.path} to={`/company/${number}/${t.path}`}>
                  {t.label}
                </NavLink>
              ))}
            </nav>
            {tab === "overview" && <OverviewTab snapshot={data} />}
            {tab === "officers" && <OfficersTab snapshot={data} />}
            {tab === "ownership" && <OwnershipTab number={data.profile.company_number} />}
            {tab === "filings" && <FilingsTab number={data.profile.company_number} />}
            {tab === "ask" && <AskTab key={data.profile.company_number} number={data.profile.company_number} />}
            {!TABS.some((t) => t.path === tab) && <p className="notice">No such tab.</p>}
          </>
        )}
      </Async>
    </section>
  );
}
