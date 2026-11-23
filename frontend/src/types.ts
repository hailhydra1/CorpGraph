// Mirrors corpgraph/models/*.py. Keep in step with the pydantic models.

export interface CompanyRef {
  company_number: string;
  name: string;
  status: string | null;
  company_type: string | null;
  date_of_creation: string | null;
  address: string | null;
  matched_on: string | null;
}

export interface LookupResult {
  status: "found" | "candidates" | "not_found" | "unsupported_country" | "invalid_input";
  company: CompanyRef | null;
  candidates: CompanyRef[];
  total_candidates: number;
  message: string | null;
}

export interface Address {
  care_of: string | null;
  po_box: string | null;
  premises: string | null;
  address_line_1: string | null;
  address_line_2: string | null;
  locality: string | null;
  region: string | null;
  postal_code: string | null;
  country: string | null;
}

export interface AccountsInfo {
  next_due: string | null;
  next_period_end: string | null;
  overdue: boolean | null;
  last_period_end: string | null;
  last_type: string | null;
}

export interface ConfirmationStatementInfo {
  last_made_up_to: string | null;
  next_due: string | null;
  next_made_up_to: string | null;
  overdue: boolean | null;
}

export interface Profile {
  company_number: string;
  name: string;
  status: string | null;
  status_detail: string | null;
  company_type: string | null;
  subtype: string | null;
  jurisdiction: string | null;
  date_of_creation: string | null;
  date_of_cessation: string | null;
  sic_codes: string[];
  accounts: AccountsInfo | null;
  confirmation_statement: ConfirmationStatementInfo | null;
}

export interface PreviousName {
  name: string;
  effective_from: string | null;
  ceased_on: string | null;
}

export interface Officer {
  name: string;
  role: string | null;
  appointed_on: string | null;
  appointed_before: string | null;
  resigned_on: string | null;
  nationality: string | null;
  country_of_residence: string | null;
  occupation: string | null;
}

export interface Charge {
  charge_number: number | null;
  charge_code: string | null;
  status: string | null;
  created_on: string | null;
  delivered_on: string | null;
  satisfied_on: string | null;
  classification: string | null;
  persons_entitled: string[];
  particulars: string | null;
}

export interface InsolvencyCase {
  type: string | null;
  number: string | null;
  dates: { type: string; date: string | null }[];
  practitioners: {
    name: string;
    role: string | null;
    appointed_on: string | null;
    ceased_to_act_on: string | null;
  }[];
  notes: string[];
}

export interface CompanySnapshot {
  profile: Profile;
  registered_office: Address | null;
  previous_names: PreviousName[];
  officers: Officer[];
  officers_active_count: number;
  officers_resigned_count: number;
  charges: Charge[];
  insolvency_status: string[];
  insolvency_cases: InsolvencyCase[];
}

export type NodeKind =
  | "company"
  | "individual"
  | "legal_person"
  | "super_secure"
  | "external"
  | "other";

export interface OwnershipNode {
  id: string;
  kind: NodeKind;
  name: string | null;
  company_number: string | null;
  status: string | null;
  country: string | null;
  place_registered: string | null;
  registration_number: string | null;
  stop_reason: "no_active_psc" | "max_depth" | null;
  statements: string[];
  note: string | null;
}

export interface OwnershipEdge {
  owner_id: string;
  owned_id: string;
  natures_of_control: string[];
  notified_on: string | null;
  source_company_number: string;
  closes_cycle: boolean;
}

export interface OwnershipChain {
  root_id: string;
  max_depth: number;
  nodes: OwnershipNode[];
  edges: OwnershipEdge[];
}

export interface FilingItem {
  transaction_id: string;
  category: string | null;
  subcategory: string | null;
  type: string;
  description: string | null;
  description_values: Record<string, unknown>;
  date: string;
  action_date: string | null;
  made_up_date: string | null;
  accounts_type: string | null;
  paper_filed: boolean;
  pages: number | null;
  document_id: string | null;
  annotations: { text: string | null; date: string | null }[];
  has_document: boolean;
}

export interface FilingHistory {
  company_number: string;
  total_count: number;
  start_index: number;
  items_per_page: number;
  items: FilingItem[];
}

export interface DocumentInfo {
  document_id: string;
  company_number: string | null;
  category: string | null;
  pages: number | null;
  significant_date: string | null;
  created_at: string | null;
  formats: { content_type: string; content_length: number | null }[];
  has_pdf: boolean;
  has_ixbrl: boolean;
}

export interface FilingDocument {
  filing: FilingItem;
  document: DocumentInfo;
}

// --- questions (7.2) -------------------------------------------------------------------------

export type PipelineStep =
  | "plan"
  | "route"
  | "select"
  | "figures"
  | "triage"
  | "extract"
  | "answer"
  | "done";

/** One progress event of the Q&A pipeline, as streamed by POST /companies/{n}/ask. */
export interface PipelineEvent {
  step: PipelineStep;
  message: string;
  data: Record<string, unknown>;
}

export type AnswerStatus =
  | "answered"
  | "not_in_filing"
  | "not_found"
  | "unverified"
  | "not_answerable"
  | "refused";

export interface Citation {
  source_id: string;
  kind: "register" | "ixbrl" | "page";
  label: string;
  transaction_id: string | null;
  document_id: string | null;
  /** A position in the PDF (what the viewer counts), not the number printed on the page. */
  page: number | null;
  quote: string | null;
  verified: boolean;
}

export interface Answer {
  status: AnswerStatus;
  text: string;
  citations: Citation[];
  facts: string[];
  caveats: string[];
  method: "register" | "ixbrl" | "pdf" | null;
  timings: Record<string, number>;
}
