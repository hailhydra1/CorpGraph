import { describe, expect, it } from "vitest";

import {
  describeControl,
  filingTitle,
  formatBytes,
  formatDate,
  humanise,
  natureOfControl,
} from "./format";
import type { FilingItem } from "./types";

function filing(overrides: Partial<FilingItem>): FilingItem {
  return {
    transaction_id: "t1",
    category: null,
    subcategory: null,
    type: "XX",
    description: null,
    description_values: {},
    date: "2020-01-01",
    action_date: null,
    made_up_date: null,
    accounts_type: null,
    paper_filed: false,
    pages: null,
    document_id: null,
    annotations: [],
    has_document: false,
    ...overrides,
  };
}

describe("formatDate", () => {
  it("formats ISO dates", () => {
    expect(formatDate("2015-03-31")).toBe("31 Mar 2015");
    expect(formatDate("1999-12-01")).toBe("1 Dec 1999");
  });
  it("shows a dash for missing dates and leaves other text alone", () => {
    expect(formatDate(null)).toBe("—");
    expect(formatDate("")).toBe("—");
    expect(formatDate("not a date")).toBe("not a date");
    expect(formatDate("2015-13-01")).toBe("2015-13-01");
  });
});

describe("humanise", () => {
  it("turns kebab-case codes into sentences", () => {
    expect(humanise("corporate-director")).toBe("Corporate director");
    expect(humanise("total-exemption-full")).toBe("Total exemption full");
  });
  it("handles missing values", () => {
    expect(humanise(null)).toBe("—");
  });
});

describe("natureOfControl", () => {
  it("shortens share and voting ranges", () => {
    expect(natureOfControl("ownership-of-shares-75-to-100-percent")).toBe("Shares 75–100%");
    expect(natureOfControl("ownership-of-shares-25-to-50-percent")).toBe("Shares 25–50%");
    expect(natureOfControl("voting-rights-50-to-75-percent")).toBe("Voting rights 50–75%");
  });
  it("keeps the trust and firm qualifiers", () => {
    expect(natureOfControl("ownership-of-shares-75-to-100-percent-as-trust")).toBe(
      "Shares 75–100% (as trustee)",
    );
    expect(natureOfControl("voting-rights-25-to-50-percent-as-firm")).toBe(
      "Voting rights 25–50% (as firm)",
    );
    expect(
      natureOfControl("ownership-of-shares-25-to-50-percent-as-trust-limited-liability-partnership"),
    ).toBe("Shares 25–50% (as trustee, LLP)");
  });
  it("names the codes that have no percentage", () => {
    expect(natureOfControl("right-to-appoint-and-remove-directors")).toBe(
      "Appoints/removes directors",
    );
    expect(natureOfControl("significant-influence-or-control")).toBe(
      "Significant influence or control",
    );
  });
  it("handles the overseas-entity 'more than 25%' form", () => {
    expect(
      natureOfControl("ownership-of-shares-more-than-25-percent-registered-overseas-entity"),
    ).toBe("Shares over 25% (overseas entity)");
  });
  it("falls back to a plain version of a code it does not know, rather than guessing", () => {
    expect(natureOfControl("some-new-nature")).toBe("Some new nature");
    expect(natureOfControl("ownership-of-shares-odd-shape")).toBe(
      "Ownership of shares odd shape",
    );
  });
});

describe("describeControl", () => {
  it("joins every nature", () => {
    expect(
      describeControl([
        "ownership-of-shares-75-to-100-percent",
        "voting-rights-75-to-100-percent",
      ]),
    ).toBe("Shares 75–100% · Voting rights 75–100%");
  });
  it("says so when there are none", () => {
    expect(describeControl([])).toBe("Control not specified");
  });
});

describe("filingTitle", () => {
  it("describes accounts by the period they cover, not the filing date", () => {
    const item = filing({
      category: "accounts",
      description: "accounts-with-accounts-type-micro-entity",
      made_up_date: "2012-12-31",
      accounts_type: "micro-entity",
      date: "2013-09-20",
    });
    expect(filingTitle(item)).toBe("Accounts for period ending 31 Dec 2012 (micro-entity)");
  });
  it("uses the text of legacy filings", () => {
    const item = filing({
      description: "legacy",
      description_values: { description: "Return of allotment of shares" },
    });
    expect(filingTitle(item)).toBe("Return of allotment of shares");
  });
  it("uses the annotation text", () => {
    const item = filing({
      description: "annotation",
      annotations: [{ text: "Clarification: a second filed CS01 was registered", date: null }],
    });
    expect(filingTitle(item)).toBe("Clarification: a second filed CS01 was registered");
  });
  it("humanises ordinary description codes and falls back to the form type", () => {
    expect(filingTitle(filing({ description: "confirmation-statement-with-no-updates" }))).toBe(
      "Confirmation statement with no updates",
    );
    expect(filingTitle(filing({ description: null, type: "CS01" }))).toBe("CS01");
  });
});

describe("formatBytes", () => {
  it("scales units", () => {
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(20 * 1024)).toBe("20 KB");
    expect(formatBytes(14_316_485)).toBe("13.7 MB");
    expect(formatBytes(null)).toBe("");
  });
});
