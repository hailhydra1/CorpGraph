import re

from corpgraph.ch import CompaniesHouseClient, NotFoundError
from corpgraph.lookup import normalise_company_number
from corpgraph.models import (
    NodeKind,
    OwnershipChain,
    OwnershipEdge,
    OwnershipNode,
    Psc,
    PscKind,
    StopReason,
)
from corpgraph.ownership.psc import fetch_pscs

DEFAULT_MAX_DEPTH = 10

# Companies House words these freely ("United Kingdom (England And Wales)", "England", "Companies
# House"), so a UK signal is a whole word from this list in the place, country or legal authority.
# Jersey, Guernsey and the Isle of Man are not UK and deliberately do not match.
_UK_SIGNAL = re.compile(
    r"\b(companies house|united kingdom|great britain|uk|england|scotland|wales"
    r"|northern ireland)\b",
    re.IGNORECASE,
)


async def build_ownership_chain(
    client: CompaniesHouseClient, company_number: str, max_depth: int = DEFAULT_MAX_DEPTH
) -> OwnershipChain:
    """Follow active corporate PSCs upward from one UK company.

    Only a corporate PSC that Companies House says is registered in the UK is followed, using the
    registration number it gives; that number is never looked up on the strength of the number
    alone, because a foreign registry's number can collide with a UK one. The chain stops at an
    individual, a legal person (e.g. a minister), a non-UK entity, a company with no active PSC, a
    cycle, or `max_depth` steps above the starting company.

    Raises ValueError for a malformed number and NotFoundError if the company does not exist.
    """
    number = normalise_company_number(company_number)
    if number is None:
        raise ValueError(f"'{company_number}' is not a valid company number")
    return await _Builder(client, max_depth).build(number)


class _Builder:
    def __init__(self, client: CompaniesHouseClient, max_depth: int) -> None:
        self._client = client
        self._max_depth = max_depth
        self._nodes: dict[str, OwnershipNode] = {}
        self._edges: list[OwnershipEdge] = []
        # Companies whose owners have been read; reaching one again adds an edge and no more work.
        self._expanded: set[str] = set()

    async def build(self, number: str) -> OwnershipChain:
        root = await self._company_node(number)
        if root is None:
            raise NotFoundError(f"No company with number {number}")
        await self._expand(root, 0, (root.id,))
        return OwnershipChain(
            root_id=root.id,
            max_depth=self._max_depth,
            nodes=list(self._nodes.values()),
            edges=self._edges,
        )

    async def _expand(self, node: OwnershipNode, depth: int, path: tuple[str, ...]) -> None:
        """Read the active PSCs of `node` and climb into the UK companies among them.

        Depth-first and sequential, so `path` is exactly the chain of companies being climbed and a
        repeat on it is a true cycle, not a company reached by two different routes.
        """
        assert node.company_number is not None
        if depth >= self._max_depth:
            node.stop_reason = StopReason.MAX_DEPTH
            return

        node.stop_reason = None
        self._expanded.add(node.id)
        register = await fetch_pscs(self._client, node.company_number)
        active = register.active_pscs
        if not active:
            node.stop_reason = StopReason.NO_ACTIVE_PSC
            node.statements = [s.text for s in register.active_statements]
            return

        for index, psc in enumerate(active):
            owner = await self._owner_node(psc, node.company_number, index)
            cycle = owner.id in path
            self._edges.append(
                OwnershipEdge(
                    owner_id=owner.id,
                    owned_id=node.id,
                    natures_of_control=psc.natures_of_control,
                    notified_on=psc.notified_on,
                    source_company_number=node.company_number,
                    closes_cycle=cycle,
                )
            )
            if owner.kind is not NodeKind.COMPANY or cycle:
                continue
            # A company first met at the depth limit is climbed after all if a shorter route
            # reaches it later.
            if owner.id not in self._expanded or owner.stop_reason is StopReason.MAX_DEPTH:
                await self._expand(owner, depth + 1, (*path, owner.id))

    async def _owner_node(self, psc: Psc, owned_number: str, index: int) -> OwnershipNode:
        if psc.kind is PscKind.CORPORATE_ENTITY:
            return await self._corporate_node(psc, owned_number, index)

        name = psc.name
        if psc.kind is PscKind.LEGAL_PERSON:
            ident = psc.identification
            # The same public body can own several companies in the chain, so it is one node.
            return self._add(
                OwnershipNode(
                    id=f"legal_person:{_key(name, ident.legal_authority if ident else None)}",
                    kind=NodeKind.LEGAL_PERSON,
                    name=name,
                    country=ident.legal_authority if ident else None,
                )
            )

        # Individuals are never merged across companies: the same name on two registers is not
        # evidence of the same person, and the chain must not become a profile of anyone.
        kind = {
            PscKind.INDIVIDUAL: NodeKind.INDIVIDUAL,
            PscKind.SUPER_SECURE: NodeKind.SUPER_SECURE,
        }.get(psc.kind, NodeKind.OTHER)
        return self._add(
            OwnershipNode(
                id=f"{kind.value}:{owned_number}:{index}",
                kind=kind,
                name=name,
                note=f"Unrecognised PSC kind '{psc.source_kind}'."
                if kind is NodeKind.OTHER
                else None,
            )
        )

    async def _corporate_node(self, psc: Psc, owned_number: str, index: int) -> OwnershipNode:
        ident = psc.identification
        raw_number = ident.registration_number if ident else None
        is_uk = ident is not None and any(
            _UK_SIGNAL.search(v)
            for v in (ident.place_registered, ident.country_registered, ident.legal_authority)
            if v
        )

        note = None
        if is_uk:
            number = normalise_company_number(raw_number) if raw_number else None
            if number is None:
                note = "Registered in the UK but with no usable company number."
            else:
                company = await self._company_node(number)
                if company is not None:
                    return company
                note = f"Registered in the UK as {number} but no such company was found."

        country = (ident.country_registered or ident.legal_authority) if ident else None
        place = ident.place_registered if ident else None
        has_identity = bool(raw_number and (place or country))
        key = _key(psc.name, place, raw_number) if has_identity else f"{owned_number}:{index}"
        return self._add(
            OwnershipNode(
                id=f"external:{key}",
                kind=NodeKind.EXTERNAL,
                name=psc.name,
                country=country,
                place_registered=place,
                registration_number=raw_number,
                note=note,
            )
        )

    async def _company_node(self, number: str) -> OwnershipNode | None:
        """The node for a UK company, or None if Companies House has no such company."""
        node_id = f"company:{number}"
        if node_id in self._nodes:
            return self._nodes[node_id]
        try:
            profile = await self._client.get_json(f"/company/{number}")
        except NotFoundError:
            return None
        return self._add(
            OwnershipNode(
                id=node_id,
                kind=NodeKind.COMPANY,
                name=profile.get("company_name"),
                company_number=number,
                status=profile.get("company_status"),
            )
        )

    def _add(self, node: OwnershipNode) -> OwnershipNode:
        return self._nodes.setdefault(node.id, node)


def _key(*parts: str | None) -> str:
    return "|".join(re.sub(r"\s+", " ", p).strip().casefold() for p in parts if p)
