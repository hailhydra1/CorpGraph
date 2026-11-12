"""Read the tagged values out of an inline-XBRL accounts file (6.4).

Companies House serves accounts filed as iXBRL as XHTML (the `xhtml` format of the Document API,
see documents.py). Every number the preparer tagged is an `ix:nonFraction` element, and its
meaning is spread over four places that this module joins up:

* the element: the concept's name, the context it belongs to, the unit, and how to turn the text
  into a number (`format`, `scale`, `sign`);
* the context (`xbrli:context` in `ix:header`): the period, and the dimensions when the fact is
  about a part of the company (a share class, a component of equity) and not the company;
* the unit (`xbrli:unit`): GBP, EUR, pure, shares;
* the taxonomy namespace, which tells FRC's UK concepts from IFRS or a company's own extension.

Principles, because a wrong number is worse than a missing one:

* A value that cannot be read exactly (an unknown format, a garbled number) is left out and
  reported in `problems`; the caller then falls back to the PDF path. Nothing is guessed.
* Namespace prefixes are the preparer's choice (`ns5`, `core`, `uk-core`), so concepts are
  matched on namespace URI plus local name, never on the prefix.
* The file is untrusted input: entities are not expanded and nothing is fetched while parsing.
* The names of directors, secretaries and auditors are tagged in the file and are not read.
"""

import argparse
import asyncio
import re
import sys
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

from lxml import etree

from corpgraph.ch import CompaniesHouseClient
from corpgraph.filings.documents import DocumentStore, fetch_filing_document
from corpgraph.models.ixbrl import FactPeriod, IxbrlFact, IxbrlReport

# Inline XBRL 1.0 (2008) and 1.1 (2013): both are in use in current filings.
IX_NAMESPACES = frozenset(
    {"http://www.xbrl.org/2013/inlineXBRL", "http://www.xbrl.org/2008/inlineXBRL"}
)
XBRLI = "http://www.xbrl.org/2003/instance"
XBRLDI = "http://xbrl.org/2006/xbrldi"
XSI_NIL = "{http://www.w3.org/2001/XMLSchema-instance}nil"

# Accounts are a few hundred kB; the biggest iXBRL documents are a few MB.
MAX_BYTES = 30 * 1024 * 1024
MAX_PROBLEMS = 20


class IxbrlError(ValueError):
    """The file is not readable inline XBRL (not XML, or far too large)."""


# --- number and text transformations ------------------------------------------------------------
# An iXBRL fact's text is what the reader sees ("1,234.50", "-", "29 August 2025"); the `format`
# attribute names the transformation back to the value. Registries from 2008 (ixt), 2011 (ixt2),
# 2015 (ixt3) and 2020 (ixt4) all appear in real filings and use different names for the same
# thing, so formats are matched on the local name (the part after the prefix).

# local name -> (thousands separator, decimal separator)
_NUMBER_FORMATS = {
    "numdotdecimal": (",", "."),
    "numcommadot": (",", "."),
    "num-dot-decimal": (",", "."),
    "numcommadecimal": (".", ","),
    "numdotcomma": (".", ","),
    "num-comma-decimal": (".", ","),
    "numspacedot": (" ", "."),
    "numspacecomma": (" ", ","),
}
# Formats that mean "nil" in print: a dash, or the word nil, displayed in place of a zero.
_ZERO_FORMATS = {"zerodash", "numdash", "fixedzero", "fixed-zero", "zerodashes"}
_DASHES = "-‐‑‒–—−"

_MONTHS = {
    name: number
    for number, names in enumerate(
        [
            ("january", "jan"),
            ("february", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sep", "sept"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ],
        start=1,
    )
    for name in names
}


def _local(name: str) -> str:
    return name.rsplit(":", 1)[-1]


def parse_number(text: str, fmt: str | None) -> Decimal:
    """The number a fact's text stands for, before scale and sign. Raises ValueError if the text
    is not exactly in the lexical form its format promises."""
    text = text.strip()
    kind = _local(fmt) if fmt else None
    if kind in _ZERO_FORMATS:
        if (text and all(ch in _DASHES or ch.isspace() for ch in text)) or text.lower() == "nil":
            return Decimal(0)
        raise ValueError(f"{text!r} is not a nil marker for format {fmt}")
    if kind is None:
        thousands, decimal = "", "."
    elif kind in _NUMBER_FORMATS:
        thousands, decimal = _NUMBER_FORMATS[kind]
    else:
        raise ValueError(f"unsupported number format {fmt}")
    digits = r"\d+"
    grouped = rf"\d{{1,3}}(?:{re.escape(thousands)}\d{{3}})+" if thousands else digits
    pattern = rf"(?:{grouped}|{digits})(?:{re.escape(decimal)}\d+)?|{re.escape(decimal)}\d+"
    if not re.fullmatch(pattern, text):
        raise ValueError(f"{text!r} is not a valid number for format {fmt or 'none'}")
    if thousands:
        text = text.replace(thousands, "")
    try:
        return Decimal(text.replace(decimal, "."))
    except InvalidOperation as exc:  # the pattern should make this unreachable
        raise ValueError(f"{text!r} is not a number") from exc


def parse_date(text: str, fmt: str | None) -> date:
    """A date fact's text as a date; ValueError if the format is not one of the few known."""
    text = " ".join(text.split())
    kind = _local(fmt) if fmt else None
    try:
        if kind in (None, "dateiso8601", "dateiso", "date-year-month-day"):
            return date.fromisoformat(text)
        if kind in (
            "datedaymonthyear",
            "datedaymonthyearen",
            "datelonguk",
            "dateshortuk",
            "dateslasheu",
            "datedoteu",
        ):
            named = re.fullmatch(r"(\d{1,2})\s+([A-Za-z]+)\.?\s+(\d{4})", text)
            if named:  # 29 August 2025
                day, month, year = named.groups()
                return date(int(year), _MONTHS[month.lower()], int(day))
            # 29.8.2025, 29/08/2025. A two-digit year ("31.10.25") is NOT accepted: its century is
            # a convention of the format's registry, not something to guess.
            day, month, year = re.fullmatch(r"(\d{1,2})\W+(\d{1,2})\W+(\d{4})", text).groups()
            return date(int(year), int(month), int(day))
        if kind in ("datelongus", "dateshortus"):
            month, day, year = re.fullmatch(
                r"([A-Za-z]+)\.?\s+(\d{1,2}),?\s+(\d{4})", text
            ).groups()
            return date(int(year), _MONTHS[month.lower()], int(day))
        if kind == "dateslashus":
            month, day, year = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", text).groups()
            return date(int(year), int(month), int(day))
    except (AttributeError, KeyError, ValueError) as exc:
        raise ValueError(f"{text!r} is not a date in format {fmt or 'none'}") from exc
    raise ValueError(f"unsupported date format {fmt}")


def parse_bool(text: str, fmt: str | None) -> bool:
    kind = _local(fmt) if fmt else None
    if kind == "booleantrue":
        return True
    if kind == "booleanfalse":
        return False
    if text.strip().lower() in ("true", "false"):
        return text.strip().lower() == "true"
    raise ValueError(f"{text!r} is not a boolean in format {fmt or 'none'}")


# --- the report-level facts that are kept as text ------------------------------------------------
# Only these, by local name. Narrative text (policies, directors' report) is not needed to read
# figures, and the names of people are not to be read at all.
_TEXT_CONCEPTS = {
    "UKCompaniesHouseRegisteredNumber",
    "EntityCurrentLegalOrRegisteredName",
    "StartDateForPeriodCoveredByReport",
    "EndDateForPeriodCoveredByReport",
    "BalanceSheetDate",
    "EntityDormantTruefalse",
}
_DATE_CONCEPTS = {
    "StartDateForPeriodCoveredByReport",
    "EndDateForPeriodCoveredByReport",
    "BalanceSheetDate",
}


def _is_pl_not_delivered(concept: str) -> bool:
    # e.g. StatementThatDirectorsHaveElectedNotToDeliverProfitLossAccountUnderSection4445A...
    return "NotToDeliver" in concept and "ProfitLoss" in concept


# --- the parser ----------------------------------------------------------------------------------


class _Collector:
    """Gathers problems, capped so a broken file cannot produce a huge report."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self._dropped = 0

    def add(self, line: str) -> None:
        if len(self.lines) < MAX_PROBLEMS:
            self.lines.append(line)
        else:
            self._dropped += 1

    def result(self) -> list[str]:
        if self._dropped:
            return [*self.lines, f"... and {self._dropped} more"]
        return self.lines


def _parse_xml(data: bytes) -> etree._Element:
    if len(data) > MAX_BYTES:
        raise IxbrlError(f"document is {len(data):,} bytes, over the {MAX_BYTES:,} byte limit")
    parser = etree.XMLParser(
        resolve_entities=False,  # no entity expansion (billion laughs, external files)
        no_network=True,
        load_dtd=False,
        dtd_validation=False,
        huge_tree=False,
        remove_comments=True,
        remove_pis=True,
    )
    try:
        return etree.fromstring(data, parser)
    except etree.XMLSyntaxError as exc:
        raise IxbrlError(f"not well-formed XML: {exc}") from exc


def _iso(text: str | None) -> date | None:
    match = re.match(r"\s*(\d{4}-\d{2}-\d{2})", text or "")
    try:
        return date.fromisoformat(match.group(1)) if match else None
    except ValueError:
        return None


def _read_contexts(root, problems: _Collector) -> dict[str, tuple[FactPeriod, dict[str, str]]]:
    contexts: dict[str, tuple[FactPeriod, dict[str, str]]] = {}
    for ctx in root.iter(f"{{{XBRLI}}}context"):
        cid = ctx.get("id")
        period = ctx.find(f"{{{XBRLI}}}period")
        if cid is None or period is None:
            continue
        instant = period.findtext(f"{{{XBRLI}}}instant")
        start = period.findtext(f"{{{XBRLI}}}startDate")
        end = period.findtext(f"{{{XBRLI}}}endDate")
        if instant is not None:
            when = _iso(instant)
            fact_period = FactPeriod(start=None, end=when) if when else None
        else:
            first, last = _iso(start), _iso(end)
            fact_period = FactPeriod(start=first, end=last) if first and last else None
        if fact_period is None:
            problems.add(f"context {cid}: no readable instant or start/end date")
            continue
        dimensions: dict[str, str] = {}
        for member in ctx.iter(f"{{{XBRLDI}}}explicitMember"):
            dimensions[_local(member.get("dimension", "?"))] = _local((member.text or "").strip())
        for member in ctx.iter(f"{{{XBRLDI}}}typedMember"):
            value = "".join(member.itertext()).strip()
            dimensions[_local(member.get("dimension", "?"))] = value
        contexts[cid] = (fact_period, dimensions)
    return contexts


def _read_units(root) -> dict[str, str]:
    units: dict[str, str] = {}
    for unit in root.iter(f"{{{XBRLI}}}unit"):
        uid = unit.get("id")
        if uid is None:
            continue
        divide = unit.find(f"{{{XBRLI}}}divide")
        if divide is not None:
            top = [_local(m.text or "") for m in divide.iter(f"{{{XBRLI}}}measure")]
            units[uid] = "/".join(top)
        else:
            units[uid] = "*".join(_local(m.text or "") for m in unit.iter(f"{{{XBRLI}}}measure"))
    return units


def _qname(element, name: str) -> tuple[str, str] | None:
    """(namespace URI, local name) of a prefixed attribute value such as name="ns5:Equity"."""
    prefix, sep, local = name.partition(":")
    if not sep:
        prefix, local = None, name
    uri = element.nsmap.get(prefix)
    return (uri, local) if uri and local else None


def parse_ixbrl(data: bytes | str) -> IxbrlReport:
    """The tagged facts of an inline-XBRL document and what it says about itself.

    Raises IxbrlError if `data` is not well-formed XML or is over MAX_BYTES; anything unreadable
    inside a well-formed document goes to `problems` instead.
    """
    root = _parse_xml(data.encode() if isinstance(data, str) else data)
    problems = _Collector()
    contexts = _read_contexts(root, problems)
    units = _read_units(root)

    facts: list[IxbrlFact] = []
    seen: dict[tuple, set[Decimal]] = {}
    text_facts: dict[str, str] = {}
    flags: dict[str, bool] = {}
    pl_not_delivered = False
    entity_ids: list[str] = []

    for element in root.iter():
        tag = element.tag
        if not isinstance(tag, str):
            continue
        namespace, _, local = tag[1:].partition("}") if tag.startswith("{") else ("", "", tag)
        if namespace in IX_NAMESPACES and local == "nonFraction":
            _read_numeric(element, contexts, units, facts, seen, problems)
        elif namespace in IX_NAMESPACES and local == "nonNumeric":
            name = element.get("name") or ""
            concept = _local(name)
            is_pl = _is_pl_not_delivered(concept)
            if concept not in _TEXT_CONCEPTS and not is_pl:
                continue
            if element.get(XSI_NIL) == "true":
                continue
            text = " ".join("".join(element.itertext()).split())
            if is_pl:
                pl_not_delivered = pl_not_delivered or bool(text)
                continue
            _read_text_fact(element, concept, text, text_facts, flags, problems)
        elif namespace == XBRLI and local == "identifier" and element.text:
            entity_ids.append(element.text.strip())

    taxonomies = sorted({f.taxonomy for f in facts})
    period_start = _text_date(text_facts, "StartDateForPeriodCoveredByReport")
    period_end = _text_date(text_facts, "EndDateForPeriodCoveredByReport")
    balance_sheet = _text_date(text_facts, "BalanceSheetDate")
    if period_end is None:
        period_start, period_end = _period_from_facts(facts, balance_sheet)
    number = text_facts.get("UKCompaniesHouseRegisteredNumber") or (
        entity_ids[0] if entity_ids else None
    )
    return IxbrlReport(
        company_number=number,
        company_name=text_facts.get("EntityCurrentLegalOrRegisteredName"),
        period_start=period_start,
        period_end=period_end,
        balance_sheet_date=balance_sheet,
        dormant=flags.get("EntityDormantTruefalse"),
        profit_and_loss_not_delivered=pl_not_delivered,
        facts=facts,
        taxonomies=taxonomies,
        problems=problems.result(),
    )


def _read_numeric(element, contexts, units, facts, seen, problems: _Collector) -> None:
    name = element.get("name") or ""
    where = f"{name} in context {element.get('contextRef')}"
    if element.get(XSI_NIL) == "true":
        return  # reported as "no value", not as zero
    qname = _qname(element, name)
    context = contexts.get(element.get("contextRef") or "")
    if qname is None or context is None:
        problems.add(f"{where}: unknown concept namespace or context")
        return
    try:
        value = parse_number("".join(element.itertext()), element.get("format"))
        scale = int(element.get("scale") or 0)
    except ValueError as exc:
        problems.add(f"{where}: {exc}")
        return
    if value and element.get("sign") == "-":
        value = -value
    value = value.scaleb(scale)
    if value.as_tuple().exponent > 0:  # 1E+3 -> 1000, so it prints and serialises as a number
        value = value.quantize(Decimal(1))
    decimals_text = element.get("decimals")
    decimals = None if decimals_text in (None, "INF") else _int_or_none(decimals_text)
    period, dimensions = context
    unit = units.get(element.get("unitRef") or "")
    key = (qname, period.start, period.end, unit, tuple(sorted(dimensions.items())))
    values = seen.setdefault(key, set())
    if value in values:
        return  # the same number shown twice (statement and note)
    if values:
        problems.add(f"{where}: conflicting values {sorted(values | {value})}")
    values.add(value)
    facts.append(
        IxbrlFact(
            concept=qname[1],
            taxonomy=qname[0],
            value=value,
            unit=unit,
            decimals=decimals,
            period=period,
            dimensions=dimensions,
            printed_negative=_printed_negative(element),
        )
    )


def _printed_negative(element) -> bool:
    """Does the page print this number as a negative: "(1,234)" or "-1,234" with the bracket or
    the minus outside the tag? Best effort, looking only at the text right before and after the
    element: a bracket opened higher up the markup is not seen (so a miss means "not known to be
    negative", never "known to be positive").
    """
    previous = element.getprevious()
    parent = element.getparent()
    before = (
        (previous.tail or "")
        if previous is not None
        else ((parent.text or "") if parent is not None else "")
    )
    after = element.tail or ""
    if before.rstrip().endswith("(") and after.lstrip().startswith(")"):
        return True
    return before.endswith(("-", "−", "–"))


def _int_or_none(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        return None


def _read_text_fact(element, concept, text, text_facts, flags, problems: _Collector) -> None:
    fmt = element.get("format")
    try:
        if concept.endswith("Truefalse"):
            flags.setdefault(concept, parse_bool(text, fmt))
        elif concept in _DATE_CONCEPTS:
            text_facts.setdefault(concept, parse_date(text, fmt).isoformat())
        elif text:
            text_facts.setdefault(concept, text)
    except ValueError as exc:
        problems.add(f"{concept}: {exc}")


def _text_date(text_facts: dict[str, str], concept: str) -> date | None:
    return date.fromisoformat(text_facts[concept]) if concept in text_facts else None


def _period_from_facts(
    facts: list[IxbrlFact], balance_sheet: date | None
) -> tuple[date | None, date | None]:
    """The reporting period when the file does not state it: the latest period among the
    company's own (undimensioned) figures, preferring the one that ends on the balance sheet date.
    """
    durations = [f.period for f in facts if f.is_headline and not f.period.is_instant]
    if balance_sheet is not None:
        matching = [p for p in durations if p.end == balance_sheet]
        if matching:
            return max(matching, key=lambda p: p.start or p.end).start, balance_sheet
        return None, balance_sheet
    if durations:
        latest = max(durations, key=lambda p: (p.end, p.start or p.end))
        return latest.start, latest.end
    instants = [f.period.end for f in facts if f.is_headline and f.period.is_instant]
    return (None, max(instants)) if instants else (None, None)


# --- fetching and the command line ---------------------------------------------------------------


async def fetch_ixbrl_report(
    client: CompaniesHouseClient, store: DocumentStore, company_number: str, transaction_id: str
) -> IxbrlReport:
    """The tagged content of a filing's iXBRL document, downloading it first if it is not on disk.

    Raises FormatUnavailableError if the filing has no iXBRL version, NoDocumentError if it has no
    document, NotFoundError if the filing does not exist, and IxbrlError if the file cannot be
    read; in each case the caller's next step is the PDF path.
    """
    found = await fetch_filing_document(client, company_number, transaction_id)
    path = await store.get(client, found.document, "xhtml")
    return parse_ixbrl(path.read_bytes())


def render_report(report: IxbrlReport) -> str:
    """A readable listing of the company's own tagged figures, newest period first."""
    lines = [
        f"{report.company_name or '?'} ({report.company_number or '?'})",
        f"Period: {report.period_start or '?'} to {report.period_end or '?'}"
        + (
            f"   balance sheet date {report.balance_sheet_date}"
            if report.balance_sheet_date
            else ""
        ),
    ]
    if report.dormant:
        lines.append("The report says the company is dormant.")
    if report.profit_and_loss_not_delivered:
        lines.append("The directors chose not to deliver a profit and loss account.")
    lines.append(f"Taxonomy: {', '.join(report.taxonomies) or 'none'}")
    headline = [f for f in report.facts if f.is_headline]
    headline.sort(key=lambda f: (-f.period.end.toordinal(), f.concept))
    lines.append(f"\n{len(headline)} company-level figures ({len(report.facts)} tagged in all):")
    for f in headline:
        start = f"{f.period.start} to " if f.period.start else "at "
        lines.append(f"  {f.concept:<62} {f.value:>16,} {f.unit or '?':<4} {start}{f.period.end}")
    lines.extend(f"Problem: {p}" for p in report.problems)
    return "\n".join(lines)


async def _fetch_for_cli(company_number: str, transaction_id: str) -> IxbrlReport:
    from corpgraph.config import get_settings

    settings = get_settings()
    async with CompaniesHouseClient.from_settings(settings) as client:
        store = DocumentStore(Path(settings.cache_dir) / "documents")
        return await fetch_ixbrl_report(client, store, company_number, transaction_id)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m corpgraph.filings.ixbrl",
        description="Print the tagged figures of an inline-XBRL accounts file.",
    )
    parser.add_argument("file", nargs="?", help="path to an .xhtml accounts file")
    parser.add_argument("--company", help="company number (with --filing, instead of a path)")
    parser.add_argument(
        "--filing", help="filing transaction id; its iXBRL is downloaded and cached"
    )
    parser.add_argument("--json", action="store_true", help="print as JSON")
    args = parser.parse_args()
    if bool(args.file) == bool(args.company or args.filing) or bool(args.company) != bool(
        args.filing
    ):
        parser.error("give either a file path, or both --company and --filing")
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        if args.file:
            report = parse_ixbrl(Path(args.file).read_bytes())
        else:
            report = asyncio.run(_fetch_for_cli(args.company, args.filing))
    except Exception as exc:  # a CLI: say what went wrong in one line, not a traceback
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    print(report.model_dump_json(indent=2) if args.json else render_report(report))


if __name__ == "__main__":
    main()
