"""Answer a planned question from Companies House's structured data, or say it needs the filings.

The router never calls an LLM and never fetches a document. It reads the plan (5.2), fetches only
the registers that intent needs, and returns one of:

- an answer from the PSC register, the ownership chain, the officers list or the company profile;
- `filings`: the structured data cannot answer it (figures, history before the PSC register began,
  past addresses, ...) so the filing path must;
- `refused`: nothing could answer it (the planner said so, the period is before the company
  existed or in the future, or it asks about a person rather than the company: PLAN rule 7).

Dates are compared inclusively: an officer who resigned on 2014-04-04 was in office on that day,
and a PSC who ceased on a day was still on the register that day.
"""

import re
from collections import Counter
from dataclasses import dataclass
from datetime import date

from corpgraph.ch import CompaniesHouseClient
from corpgraph.lookup import normalise_company_number
from corpgraph.models import (
    Address,
    InsolvencyCase,
    Officer,
    OwnershipNode,
    PreviousName,
    Profile,
    Psc,
    PscKind,
    StopReason,
)
from corpgraph.models.qa import Period, QuestionPlan, RouteResult
from corpgraph.ownership import build_ownership_chain, fetch_pscs
from corpgraph.ownership.render import node_label
from corpgraph.snapshot import fetch_insolvency, fetch_officers, fetch_profile
from corpgraph.tracing import traced_step

# The PSC regime came into force on 6 April 2016; before that the register does not exist.
PSC_REGISTER_START = date(2016, 4, 6)

# Questions about a person rather than the company. Best effort: the planner is the first line of
# defence, and nothing here could answer these anyway (officers are listed per company only), but
# listing this company's officers in reply to "what other companies does X run" would mislead.
_PERSON_CENTRIC = re.compile(
    r"\bother (compan(?:y|ies)|directorships?|appointments?|businesses|firms|boards|roles)\b"
    r"|\bhow many (other )?(compan(?:y|ies)|directorships?|appointments?)\b"
    r"|\b(date of birth|birthday|born|home address|lives?|lived)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Window:
    """The days a question is about, both ends included."""

    start: date
    end: date


def period_window(period: Period, today: date) -> Window | None:
    """The date range of a planned period; None when it has no time dimension."""
    match period.kind:
        case "current":
            return Window(today, today)
        case "year":
            return Window(date(period.year, 1, 1), date(period.year, 12, 31))  # type: ignore[arg-type]
        case "range":
            return Window(date(period.year, 1, 1), date(period.end_year, 12, 31))  # type: ignore[arg-type]
        case "date":
            return Window(period.as_of, period.as_of)  # type: ignore[arg-type]
    return None


def _describe_window(period: Period) -> str:
    match period.kind:
        case "current":
            return "currently"
        case "year":
            return f"during {period.year}"
        case "range":
            return f"between {period.year} and {period.end_year}"
        case "date":
            return f"on {period.as_of}"
    return "at any time"


def _day(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value) if value else None
    except ValueError:
        return None


def _overlaps(start: date | None, end: date | None, window: Window | None) -> bool:
    """Whether something running from `start` to `end` (None = open) touches the window."""
    if window is None:
        return True
    return (start is None or start <= window.end) and (end is None or end >= window.start)


def _plural(word: str, count: int) -> str:
    if count == 1:
        return f"{count} {word}"
    return f"{count} {word[:-1] + 'ies' if word.endswith('y') else word + 's'}"


def _counts(words: list[str]) -> str:
    return ", ".join(_plural(w, n) for w, n in Counter(words).most_common())


def _filings(reason: str) -> RouteResult:
    return RouteResult(route="filings", reason=reason)


def _refused(reason: str) -> RouteResult:
    return RouteResult(route="refused", reason=reason)


@traced_step("route-question")
async def route_question(
    client: CompaniesHouseClient,
    company_number: str,
    plan: QuestionPlan,
    *,
    question: str | None = None,
    today: date | None = None,
) -> RouteResult:
    """Route one planned question about one company.

    `question` is only used to refuse questions about a person. Raises ValueError for a malformed
    company number and NotFoundError if the company does not exist; nothing is fetched for a plan
    that is refused outright.
    """
    number = normalise_company_number(company_number)
    if number is None:
        raise ValueError(f"'{company_number}' is not a valid company number")
    today = today or date.today()

    if not plan.answerable_in_principle:
        return _refused(plan.unanswerable_reason or "This cannot be answered from filings.")
    if question and _PERSON_CENTRIC.search(question):
        return _refused(
            "This asks about a person rather than the company. CorpGraph shows only what "
            "Companies House publishes for the company being viewed, and does not look people up "
            "across companies or report personal details."
        )

    window = period_window(plan.period, today)
    if window and window.start > today:
        return _refused(f"That period ({_describe_window(plan.period)}) is in the future.")

    parts = await fetch_profile(client, number)
    profile = parts.profile
    created = _day(profile.date_of_creation)
    if window and created and window.end < created:
        return _refused(
            f"{profile.name} was incorporated on {created}, so it did not exist "
            f"{_describe_window(plan.period)}."
        )

    match plan.intent:
        case "financial_figure":
            return _filings(
                "Financial figures come from the accounts, which are only in the filings."
            )
        case "officers":
            return await _officers(client, number, plan, profile, window)
        case "ownership":
            return await _ownership(client, number, plan, profile, window)
        case "status_event":
            return await _status_event(client, number, plan, parts.previous_names, profile, window)
        case "address":
            return _address(plan, parts.registered_office, profile)
    return _profile_facts(profile)


# --- officers -----------------------------------------------------------------------------------


def _effective_window(plan: QuestionPlan, profile: Profile, window: Window | None) -> Window | None:
    """`current` for a dissolved company means as it stood when it was dissolved."""
    ceased = _day(profile.date_of_cessation)
    if plan.period.kind == "current" and ceased is not None:
        return Window(ceased, ceased)
    return window


def _when(plan: QuestionPlan, profile: Profile) -> str:
    ceased = _day(profile.date_of_cessation)
    if plan.period.kind == "current" and ceased is not None:
        return f"at dissolution on {ceased}"
    return _describe_window(plan.period)


def _dissolved_before(profile: Profile, window: Window | None) -> date | None:
    ceased = _day(profile.date_of_cessation)
    return ceased if ceased and window and window.start > ceased else None


async def _officers(
    client: CompaniesHouseClient,
    number: str,
    plan: QuestionPlan,
    profile: Profile,
    window: Window | None,
) -> RouteResult:
    window = _effective_window(plan, profile, window)
    when = _when(plan, profile)
    if (gone := _dissolved_before(profile, window)) is not None:
        return RouteResult(
            route="officers",
            answer=f"{profile.name} was dissolved on {gone}, so it had no officers {when}.",
        )

    officers, _, _ = await fetch_officers(client, number)
    ceased = _day(profile.date_of_cessation)
    in_office: list[tuple[Officer, date | None, date | None]] = []  # officer, appointed, resigned
    uncertain = 0
    for officer in officers:
        start = _day(officer.appointed_on)
        bound = _day(officer.appointed_before)
        resigned = _day(officer.resigned_on)
        # Companies House leaves resigned_on empty for officers of a dissolved company.
        if not _overlaps(start, resigned or ceased, window):
            continue
        if start is None and (bound is None or window is None or bound > window.start):
            uncertain += 1
        in_office.append((officer, start, resigned))

    roles = [(o.role or "officer").replace("-", " ") for o, _, _ in in_office]
    facts = [_officer_line(o) for o, _, _ in in_office]
    caveats = []
    if uncertain:
        caveats.append(
            f"{_plural('officer', uncertain)} ha{'s' if uncertain == 1 else 've'} no exact "
            "appointment date (appointed before 1992 or not recorded), so may not have been in "
            "office at the start of the period."
        )
    if ceased is not None:
        caveats.append(
            f"The company was dissolved on {ceased}; Companies House records no resignation dates "
            "for the officers of a dissolved company, so they are treated as in office until then."
        )

    if not in_office:
        caveats.append("Companies House's officer list may not reach back that far.")
        return RouteResult(
            route="officers",
            answer=f"Companies House lists no officer in office {when}.",
            caveats=caveats,
        )

    answer = f"{_plural('officer', len(in_office))} in office {when}: {_counts(roles)}."
    if window and window.start != window.end:
        appointed = sum(1 for _, s, _ in in_office if s and s >= window.start)
        resigned = sum(1 for _, _, r in in_office if r and r <= window.end)
        answer += f" {appointed} appointed and {resigned} resigned in that period."
    return RouteResult(route="officers", answer=answer, facts=facts, caveats=caveats)


def _officer_line(o: Officer) -> str:
    role = (o.role or "officer").replace("-", " ")
    if o.appointed_on:
        appointed = f"appointed {o.appointed_on}"
    elif o.appointed_before:
        appointed = f"appointed before {o.appointed_before}"
    else:
        appointed = "appointment date not recorded"
    resigned = f", resigned {o.resigned_on}" if o.resigned_on else ""
    return f"{o.name} — {role}, {appointed}{resigned}"


# --- ownership ----------------------------------------------------------------------------------


async def _ownership(
    client: CompaniesHouseClient,
    number: str,
    plan: QuestionPlan,
    profile: Profile,
    window: Window | None,
) -> RouteResult:
    focus = plan.ownership_focus or "any_owner"
    period = plan.period

    if focus == "ultimate_parent":
        if period.kind != "current":
            return _filings(
                "Who was at the top of the group at a past date needs the accounts' note on the "
                "ultimate parent: the PSC registers only show who controls each company now."
            )
        return await _ultimate_parent(client, number, profile)

    window = _effective_window(plan, profile, window)
    when = _when(plan, profile)
    if window is None:
        return _filings(
            "Ownership over the whole history needs the filings: the PSC register only exists "
            "from April 2016."
        )
    if window.start < PSC_REGISTER_START:
        return _filings(
            "The PSC register only exists from April 2016, so earlier ownership must come from "
            "the filings (accounts, annual returns)."
        )
    if (gone := _dissolved_before(profile, window)) is not None:
        return RouteResult(
            route="psc_register",
            answer=f"{profile.name} was dissolved on {gone}, so it had no owners {when}.",
        )

    register = await fetch_pscs(client, number)
    held = [p for p in register.pscs if _psc_in_window(p, window)]
    caveats = []
    undated = sum(1 for p in register.pscs if p.ceased and not p.ceased_on)
    if undated:
        caveats.append(
            f"{_plural('ceased PSC', undated)} ha{'s' if undated == 1 else 've'} no cessation "
            "date and left out."
        )

    if not held:
        statements = [
            s
            for s in register.statements
            if _overlaps(_day(s.notified_on), _day(s.ceased_on), window)
        ]
        if not statements:
            return _filings(
                f"The PSC register shows no one in control {when}; the filings may say more."
            )
        return RouteResult(
            route="psc_register",
            answer=f"The PSC register has no person with significant control {when}, but states:",
            facts=[s.text for s in statements],
            caveats=caveats,
        )

    shown = held
    if focus == "immediate_parent":
        parents = [p for p in held if p.kind in (PscKind.CORPORATE_ENTITY, PscKind.LEGAL_PERSON)]
        caveats.append(
            "The register lists those with significant control (broadly over 25%), so a parent "
            "here means a company or other entity among them."
        )
        if not parents:
            return RouteResult(
                route="psc_register",
                answer=f"No parent company is on the PSC register {when}; control is held "
                f"directly by {_plural('individual', len(held))}.",
                facts=[_psc_line(p) for p in held],
                caveats=caveats,
            )
        shown = parents

    names = "; ".join(p.name or "a person whose details are withheld by law" for p in shown)
    label = "immediate parent" if focus == "immediate_parent" else "owner"
    return RouteResult(
        route="psc_register",
        answer=f"{_plural(label, len(shown))} on the PSC register {when}: {names}.",
        facts=[_psc_line(p) for p in held],
        caveats=caveats,
    )


def _psc_in_window(psc: Psc, window: Window) -> bool:
    if psc.ceased and not psc.ceased_on:
        return False
    return _overlaps(_day(psc.notified_on), _day(psc.ceased_on), window)


_KIND_LABEL = {
    PscKind.INDIVIDUAL: "individual",
    PscKind.CORPORATE_ENTITY: "company or entity",
    PscKind.LEGAL_PERSON: "legal person",
    PscKind.SUPER_SECURE: "details withheld by law",
}


def _psc_line(psc: Psc) -> str:
    name = psc.name or "Name withheld"
    kind = _KIND_LABEL.get(psc.kind, "unrecognised kind")
    natures = "; ".join(n.replace("-", " ") for n in psc.natures_of_control)
    parts = [natures or "no nature of control given"]
    if psc.notified_on:
        parts.append(f"notified {psc.notified_on}")
    if psc.ceased_on:
        parts.append(f"ceased {psc.ceased_on}")
    return f"{name} ({kind}) — {', '.join(parts)}"


async def _ultimate_parent(
    client: CompaniesHouseClient, number: str, profile: Profile
) -> RouteResult:
    chain = await build_ownership_chain(client, number)
    tops = chain.top_nodes
    if [t.id for t in tops] == [chain.root_id]:
        register = await fetch_pscs(client, number)
        reason = f"{profile.name} has no active PSC on the register"
        if register.active_statements:
            reason += f" (it states: {register.active_statements[0].text})"
        return _filings(reason + ", so the ultimate parent can only come from the filings.")

    caveats = [
        "This is the top of the PSC registers as they stand now; see the Ownership tab for the "
        "whole chain."
    ]
    if any(t.stop_reason is StopReason.MAX_DEPTH for t in chain.nodes):
        caveats.append("The chain was cut off at the depth limit, so there may be owners above.")
    names = "; ".join(t.name or "a person whose details are withheld by law" for t in tops)
    return RouteResult(
        route="ownership_chain",
        answer=f"{_plural('ultimate controlling party', len(tops))} found on the PSC registers: "
        f"{names}.",
        facts=[_top_line(t) for t in tops],
        caveats=caveats,
    )


def _top_line(node: OwnershipNode) -> str:
    notes = []
    if node.stop_reason is StopReason.NO_ACTIVE_PSC:
        notes.append("no active PSC above it")
        notes += [f"statement: {s}" for s in node.statements]
    if node.note:
        notes.append(node.note)
    return node_label(node) + (f" [{'; '.join(notes)}]" if notes else "")


# --- status events, address, everything else ---------------------------------------------------


async def _status_event(
    client: CompaniesHouseClient,
    number: str,
    plan: QuestionPlan,
    previous_names: list[PreviousName],
    profile: Profile,
    window: Window | None,
) -> RouteResult:
    status, cases = await fetch_insolvency(client, number)
    created = _day(profile.date_of_creation)
    ceased = _day(profile.date_of_cessation)

    events: list[tuple[date, str]] = []
    if created:
        events.append((created, f"{created}: incorporated"))
    for prev in previous_names:
        when = _day(prev.ceased_on) or _day(prev.effective_from)
        if when:
            span = f"{prev.effective_from or '?'} to {prev.ceased_on or '?'}"
            events.append((when, f"{when}: name '{prev.name}' ceased ({span})"))
    for case in cases:
        events += _insolvency_events(case)
    if ceased:
        events.append((ceased, f"{ceased}: dissolved"))
    if window and plan.period.kind != "current":
        # What had happened by the end of the period shapes its status, so earlier events stay.
        events = [e for e in events if e[0] <= window.end]
    events.sort(key=lambda e: e[0])

    state = profile.status or "unknown"
    if profile.status_detail:
        state += f" ({profile.status_detail})"
    if status:
        state += f"; insolvency status: {', '.join(status)}"
    facts = [text for _, text in events]
    if not cases:
        facts.append("No insolvency cases are recorded.")

    if window is None or plan.period.kind == "current":
        answer = f"{profile.name}: status {state}."
    else:
        existed = (
            f"It had been dissolved on {ceased} before then."
            if ceased and ceased < window.start
            else f"It was dissolved on {ceased} during that period."
            if ceased and ceased <= window.end
            else "It existed throughout that period."
            if created and created <= window.start
            else f"It was incorporated on {created} during that period."
        )
        answer = f"{existed} Status now: {state}."
    return RouteResult(
        route="company_profile",
        answer=answer,
        facts=facts,
        caveats=[
            "Companies House keeps only the current status; what the company was doing in an "
            "earlier period (dormant, trading, in liquidation) shows only through the dated "
            "events above."
        ]
        if window and plan.period.kind != "current"
        else [],
    )


def _insolvency_events(case: InsolvencyCase) -> list[tuple[date, str]]:
    out = []
    kind = (case.type or "case").replace("-", " ")
    for d in case.dates:
        when = _day(d.date)
        if when:
            out.append((when, f"{when}: insolvency ({kind}), {d.type.replace('-', ' ')}"))
    return out


def _address(plan: QuestionPlan, office: Address | None, profile: Profile) -> RouteResult:
    if plan.period.kind not in ("current", "none"):
        return _filings(
            "Companies House's profile holds only the current registered office; earlier "
            "addresses come from the change-of-address filings."
        )
    if office is None or not office.one_line():
        return RouteResult(
            route="company_profile",
            answer=f"Companies House shows no registered office for {profile.name}.",
        )
    ceased = _day(profile.date_of_cessation)
    return RouteResult(
        route="company_profile",
        answer=f"Registered office: {office.one_line()}.",
        caveats=[f"The company was dissolved on {ceased}; this is its last registered office."]
        if ceased
        else [],
    )


def _profile_facts(profile: Profile) -> RouteResult:
    facts = [
        f"Company type: {profile.company_type or 'not recorded'}"
        + (f" ({profile.subtype})" if profile.subtype else ""),
        f"Jurisdiction: {profile.jurisdiction or 'not recorded'}",
        f"SIC codes: {', '.join(profile.sic_codes) if profile.sic_codes else 'none recorded'}",
        f"Status: {profile.status or 'not recorded'}",
    ]
    if profile.accounts:
        a = profile.accounts
        facts.append(
            f"Accounts: last made up to {a.last_period_end or 'n/a'} ({a.last_type or 'n/a'}); "
            f"next due {a.next_due or 'n/a'}"
        )
    if profile.confirmation_statement:
        facts.append(f"Confirmation statement next due: {profile.confirmation_statement.next_due}")
    return RouteResult(
        route="company_profile",
        answer=f"Profile of {profile.name}:",
        facts=facts,
        caveats=["These are the profile fields Companies House holds today."],
    )
