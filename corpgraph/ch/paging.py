from typing import Any

from corpgraph.ch.client import CompaniesHouseClient, NotFoundError

PAGE_SIZE = 100


async def get_or_none(
    client: CompaniesHouseClient, path: str, params: dict[str, Any] | None = None
) -> Any | None:
    """Sub-resources answer 404 when there is nothing to list; treat that as empty."""
    try:
        return await client.get_json(path, params)
    except NotFoundError:
        return None


async def fetch_all(
    client: CompaniesHouseClient, path: str, total_key: str, *, missing_ok: bool = True
) -> tuple[dict, list[dict]]:
    """Walk a paged list. Returns the first page (for its counts) and every item.

    With `missing_ok` a 404 means an empty list; without it the NotFoundError propagates, for
    endpoints where a 404 can only mean the company itself does not exist.
    """
    first: dict = {}
    items: list[dict] = []
    while True:
        params = {"items_per_page": PAGE_SIZE, "start_index": len(items)}
        if missing_ok:
            page = await get_or_none(client, path, params)
        else:
            page = await client.get_json(path, params)
        if page is None:
            break
        first = first or page
        batch = page.get("items", [])
        items.extend(batch)
        if not batch or len(items) >= page.get(total_key, 0):
            break
    return first, items
