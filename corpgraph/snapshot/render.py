from corpgraph.models import Charge, CompanySnapshot, InsolvencyCase, Officer

NONE = "not recorded"


def render_snapshot(snap: CompanySnapshot) -> str:
    """Plain-text view of a snapshot, for the command line."""
    p = snap.profile
    lines = [f"{p.name} ({p.company_number})", "=" * 60]

    status = p.status or NONE
    if p.status_detail:
        status += f" ({p.status_detail})"
    lines += [
        f"Status:          {status}",
        f"Type:            {_join([p.company_type, p.subtype], ' / ')}",
        f"Jurisdiction:    {p.jurisdiction or NONE}",
        f"Incorporated:    {p.date_of_creation or NONE}",
    ]
    if p.date_of_cessation:
        lines.append(f"Ceased:          {p.date_of_cessation}")
    lines.append(f"SIC codes:       {', '.join(p.sic_codes) or NONE}")
    if p.accounts:
        a = p.accounts
        lines += [
            f"Accounts:        last made up to {a.last_period_end or NONE}"
            f"{f' ({a.last_type})' if a.last_type else ''}; "
            f"next due {a.next_due or NONE}{_overdue(a.overdue)}",
        ]
    if p.confirmation_statement:
        c = p.confirmation_statement
        lines.append(
            f"Confirmation:    last made up to {c.last_made_up_to or NONE}; "
            f"next due {c.next_due or NONE}{_overdue(c.overdue)}"
        )
    office = snap.registered_office.one_line() if snap.registered_office else None
    lines.append(f"Registered office: {office or NONE}")

    lines += ["", "Previous names"]
    if snap.previous_names:
        lines += [
            f"  {n.name}  ({n.effective_from or '?'} to {n.ceased_on or '?'})"
            for n in snap.previous_names
        ]
    else:
        lines.append("  none")

    lines += [
        "",
        f"Officers ({snap.officers_active_count} active, "
        f"{snap.officers_resigned_count} resigned per Companies House)",
    ]
    lines += _officer_block("Current", snap.current_officers)
    lines += _officer_block("Former", snap.former_officers)

    lines += ["", f"Charges ({len(snap.charges)})"]
    lines += [_charge_line(c) for c in snap.charges] or ["  none"]

    lines += ["", "Insolvency"]
    if snap.insolvency_cases or snap.insolvency_status:
        if snap.insolvency_status:
            lines.append(f"  status: {', '.join(snap.insolvency_status)}")
        lines += [_case_line(c) for c in snap.insolvency_cases]
    else:
        lines.append("  none recorded")
    return "\n".join(lines)


def _join(parts: list[str | None], sep: str) -> str:
    return sep.join(x for x in parts if x) or NONE


def _overdue(flag: bool | None) -> str:
    return " [OVERDUE]" if flag else ""


def _officer_block(title: str, officers: list[Officer]) -> list[str]:
    if not officers:
        return [f"  {title}: none"]
    lines = [f"  {title}:"]
    for o in officers:
        end = o.resigned_on or ("present" if title == "Current" else "no resignation recorded")
        start = o.appointed_on or (f"before {o.appointed_before}" if o.appointed_before else "?")
        span = f"{start} to {end}"
        detail = _join([o.role, o.occupation], ", ")
        lines.append(f"    {o.name} - {detail} ({span})")
    return lines


def _charge_line(c: Charge) -> str:
    when = f"created {c.created_on or '?'}"
    if c.satisfied_on:
        when += f", satisfied {c.satisfied_on}"
    who = f" - {'; '.join(c.persons_entitled)}" if c.persons_entitled else ""
    return f"  #{c.charge_number or '?'} {c.status or NONE} ({when}){who}"


def _case_line(c: InsolvencyCase) -> str:
    dates = ", ".join(f"{d.type} {d.date}" for d in c.dates)
    practitioners = "; ".join(f"{p.name} ({p.role or 'practitioner'})" for p in c.practitioners)
    return f"  case {c.number or '?'}: {c.type or NONE} [{dates}] {practitioners}".rstrip()
