from enum import StrEnum

from pydantic import BaseModel


class NodeKind(StrEnum):
    # A UK company found on the Companies House register; the only kind the chain climbs through.
    COMPANY = "company"
    INDIVIDUAL = "individual"
    # Public bodies, ministers, statutory corporations: not on the company register.
    LEGAL_PERSON = "legal_person"
    SUPER_SECURE = "super_secure"
    # A corporate PSC that is not a UK company (or a claimed UK company that cannot be found).
    EXTERNAL = "external"
    OTHER = "other"


class StopReason(StrEnum):
    """Why the chain does not continue above a company node."""

    NO_ACTIVE_PSC = "no_active_psc"
    MAX_DEPTH = "max_depth"


class OwnershipNode(BaseModel):
    id: str
    kind: NodeKind
    # Super-secure PSCs are published with no name.
    name: str | None = None
    # Companies only: the Companies House number and status.
    company_number: str | None = None
    status: str | None = None
    # External entities only: where Companies House says they are registered, as it words it.
    country: str | None = None
    place_registered: str | None = None
    registration_number: str | None = None
    # Companies only: set when the chain does not go above this company.
    stop_reason: StopReason | None = None
    # Companies only: active register statements, e.g. "no registrable PSC", when there is no PSC.
    statements: list[str] = []
    note: str | None = None


class OwnershipEdge(BaseModel):
    """`owner_id` has significant control over `owned_id`, as shown on `owned_id`'s PSC register."""

    owner_id: str
    owned_id: str
    # Raw Companies House codes, e.g. "ownership-of-shares-75-to-100-percent".
    natures_of_control: list[str] = []
    notified_on: str | None = None
    # The company whose PSC register states this relationship.
    source_company_number: str
    # True when `owner_id` is already one of the companies this chain passed through to get here.
    closes_cycle: bool = False


class OwnershipChain(BaseModel):
    """The active ownership graph above one company, as far as the PSC registers allow."""

    root_id: str
    max_depth: int
    nodes: list[OwnershipNode] = []
    edges: list[OwnershipEdge] = []

    def node(self, node_id: str) -> OwnershipNode:
        return next(n for n in self.nodes if n.id == node_id)

    def owners_of(self, node_id: str) -> list[OwnershipEdge]:
        return [e for e in self.edges if e.owned_id == node_id]

    @property
    def top_nodes(self) -> list[OwnershipNode]:
        """Where the chain ends: nodes that nothing in the graph owns."""
        owned = {e.owned_id for e in self.edges}
        return [n for n in self.nodes if n.id not in owned]
