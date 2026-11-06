from corpgraph.models import NodeKind, OwnershipChain, OwnershipEdge, OwnershipNode, StopReason


def render_chain(chain: OwnershipChain) -> str:
    """Plain-text tree of a chain, root first, each level listing who controls the one above."""
    shown: set[str] = set()
    lines: list[str] = []

    def walk(node: OwnershipNode, prefix: str, edge: OwnershipEdge | None, last: bool) -> None:
        branch = "" if edge is None else ("└─ " if last else "├─ ")
        label = node_label(node)
        if edge is not None:
            label = f"{label} — {_control(edge)}"
        if edge is not None and edge.closes_cycle:
            lines.append(f"{prefix}{branch}{label}  [cycle: already above in this chain]")
            return
        if node.id in shown:
            lines.append(f"{prefix}{branch}{label}  [shown above]")
            return
        shown.add(node.id)
        lines.append(f"{prefix}{branch}{label}{_stop(node)}")

        child_prefix = prefix + ("" if edge is None else ("   " if last else "│  "))
        owners = chain.owners_of(node.id)
        for i, owner_edge in enumerate(owners):
            walk(chain.node(owner_edge.owner_id), child_prefix, owner_edge, i == len(owners) - 1)

    walk(chain.node(chain.root_id), "", None, True)
    return "\n".join(lines)


def node_label(node: OwnershipNode) -> str:
    name = node.name or "(name withheld)"
    match node.kind:
        case NodeKind.COMPANY:
            status = f" [{node.status}]" if node.status else ""
            return f"{name} ({node.company_number}){status}"
        case NodeKind.INDIVIDUAL:
            return f"{name} (individual)"
        case NodeKind.LEGAL_PERSON:
            return f"{name} (legal person{f', {node.country}' if node.country else ''})"
        case NodeKind.SUPER_SECURE:
            return "Super-secure person (details withheld by law)"
        case NodeKind.EXTERNAL:
            where = ", ".join(dict.fromkeys(x for x in (node.place_registered, node.country) if x))
            number = f", no. {node.registration_number}" if node.registration_number else ""
            return f"{name} (external: {where or 'registration not stated'}{number})"
        case _:
            return f"{name} (unrecognised kind)"


def _control(edge: OwnershipEdge) -> str:
    natures = "; ".join(n.replace("-", " ") for n in edge.natures_of_control)
    since = f" (since {edge.notified_on})" if edge.notified_on else ""
    return (natures or "no nature of control given") + since


def _stop(node: OwnershipNode) -> str:
    notes = []
    if node.stop_reason is StopReason.NO_ACTIVE_PSC:
        notes.append("no active PSC")
        notes += [f"statement: {s}" for s in node.statements]
    elif node.stop_reason is StopReason.MAX_DEPTH:
        notes.append("depth limit reached, not followed further")
    if node.note:
        notes.append(node.note)
    return f"  [{'; '.join(notes)}]" if notes else ""
