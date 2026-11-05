import { useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";

import { api } from "../api";
import { Async } from "../components/Async";
import { StatusBadge } from "../components/StatusBadge";
import { formatDate, humanise } from "../format";
import { useAsync } from "../hooks";
import type { CompanyRef } from "../types";

// 8 digits, or two letters then 6 digits (SC123456, NI012345, OC301234 ...).
const COMPANY_NUMBER = /^(\d{8}|[A-Za-z]{2}\d{6})$/;

export function SearchPage() {
  const [params, setParams] = useSearchParams();
  const query = params.get("q")?.trim() ?? "";
  const [text, setText] = useState(query);
  const navigate = useNavigate();

  const results = useAsync(query ? () => api.search(query) : null, query);

  function submit(event: React.FormEvent) {
    event.preventDefault();
    const value = text.trim();
    if (!value) return;
    // A company number goes straight to the company; a name always shows candidates to pick from.
    if (COMPANY_NUMBER.test(value)) navigate(`/company/${value.toUpperCase()}/overview`);
    else setParams({ q: value });
  }

  return (
    <section className="search">
      <h1>Find a UK company</h1>
      <form onSubmit={submit}>
        <input
          autoFocus
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Company name, or a company number such as 00445790"
          aria-label="Company name or number"
        />
        <button type="submit">Search</button>
      </form>

      <Async state={results} what="results">
        {(result) => {
          if (result.status === "not_found") return <p className="notice">No companies found for “{query}”.</p>;
          if (result.status !== "candidates" && result.status !== "found")
            return <p className="notice error">{result.message ?? "That search is not supported."}</p>;
          const list = result.candidates.length ? result.candidates : result.company ? [result.company] : [];
          return (
            <>
              <p className="muted">
                {result.total_candidates > list.length
                  ? `Showing the top ${list.length} of ${result.total_candidates} matches. Pick the right company:`
                  : "Pick the right company:"}
              </p>
              <ul className="cards">
                {list.map((company) => (
                  <Candidate key={company.company_number} company={company} />
                ))}
              </ul>
            </>
          );
        }}
      </Async>
    </section>
  );
}

function Candidate({ company }: { company: CompanyRef }) {
  return (
    <li>
      <Link to={`/company/${company.company_number}/overview`} className="card">
        <div className="card-title">
          {company.name} <StatusBadge status={company.status} />
        </div>
        <div className="muted">
          {company.company_number}
          {company.company_type && ` · ${humanise(company.company_type)}`}
          {company.date_of_creation && ` · incorporated ${formatDate(company.date_of_creation)}`}
        </div>
        {company.address && <div className="muted">{company.address}</div>}
        {company.matched_on && <div className="muted">Matched on: {company.matched_on}</div>}
      </Link>
    </li>
  );
}
