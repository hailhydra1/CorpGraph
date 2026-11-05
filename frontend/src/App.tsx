import { Link, Navigate, Route, Routes } from "react-router-dom";

import { CompanyPage } from "./pages/CompanyPage";
import { SearchPage } from "./pages/SearchPage";

export function App() {
  return (
    <>
      <header className="topbar">
        <Link to="/" className="brand">
          CorpGraph
        </Link>
        <span className="tagline">UK company records from Companies House</span>
      </header>
      <main>
        <Routes>
          <Route path="/" element={<SearchPage />} />
          <Route path="/company/:number" element={<Navigate to="overview" replace />} />
          <Route path="/company/:number/:tab" element={<CompanyPage />} />
          <Route path="*" element={<p className="notice">Page not found.</p>} />
        </Routes>
      </main>
    </>
  );
}
