from corpgraph.models import FilingHistory, FilingItem


def render_filings(history: FilingHistory) -> str:
    """Plain-text table of filings, for the command line."""
    if not history.items:
        return f"No filings to show ({history.total_count} matching)."

    lines = [f"{'Filed':<11}{'Type':<11}{'Category':<24}{'Made up to':<12}{'Doc':<5}Description"]
    lines += [_row(i) for i in history.items]
    first = history.start_index + 1
    last = history.start_index + len(history.items)
    lines.append(f"\nShowing {first}-{last} of {history.total_count}.")
    return "\n".join(lines)


def _row(item: FilingItem) -> str:
    doc = "pdf" if item.has_document else "-"
    if item.has_document and item.paper_filed:
        doc = "scan"
    return (
        f"{item.date:<11}{item.type:<11}{(item.category or '-'):<24}"
        f"{(item.made_up_date or '-'):<12}{doc:<5}{_describe(item)}"
    )


def _describe(item: FilingItem) -> str:
    if item.accounts_type:
        return f"{'amended accounts' if item.type == 'AAMD' else 'accounts'}: {item.accounts_type}"
    # Old filings carry their own text; the rest only have Companies House's description code.
    if item.description == "legacy":
        return item.description_values.get("description") or "legacy"
    return item.description or "-"
