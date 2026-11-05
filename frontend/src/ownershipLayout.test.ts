import { describe, expect, it } from "vitest";

import { layoutChain, NODE_HEIGHT, NODE_WIDTH } from "./ownershipLayout";
import type { OwnershipChain, OwnershipEdge, OwnershipNode } from "./types";

function node(id: string, overrides: Partial<OwnershipNode> = {}): OwnershipNode {
  return {
    id,
    kind: "company",
    name: id,
    company_number: id,
    status: "active",
    country: null,
    place_registered: null,
    registration_number: null,
    stop_reason: null,
    statements: [],
    note: null,
    ...overrides,
  };
}

function edge(owner: string, owned: string, overrides: Partial<OwnershipEdge> = {}): OwnershipEdge {
  return {
    owner_id: owner,
    owned_id: owned,
    natures_of_control: ["ownership-of-shares-75-to-100-percent"],
    notified_on: null,
    source_company_number: owned,
    closes_cycle: false,
    ...overrides,
  };
}

function chain(nodes: OwnershipNode[], edges: OwnershipEdge[]): OwnershipChain {
  return { root_id: nodes[0].id, max_depth: 5, nodes, edges };
}

function position(laid: ReturnType<typeof layoutChain>, id: string) {
  const found = laid.nodes.find((n) => n.node.id === id);
  if (!found) throw new Error(`no node ${id}`);
  return found;
}

describe("layoutChain", () => {
  it("puts owners above the companies they control and marks the root", () => {
    const laid = layoutChain(chain([node("A"), node("B"), node("C")], [edge("B", "A"), edge("C", "B")]));
    expect(position(laid, "A").y).toBeGreaterThan(position(laid, "B").y);
    expect(position(laid, "B").y).toBeGreaterThan(position(laid, "C").y);
    expect(position(laid, "A").isRoot).toBe(true);
    expect(position(laid, "B").isRoot).toBe(false);
  });

  it("lays a single node out with no edges", () => {
    const laid = layoutChain(chain([node("A")], []));
    expect(laid.nodes).toHaveLength(1);
    expect(laid.edges).toEqual([]);
    expect(Number.isFinite(laid.nodes[0].x)).toBe(true);
  });

  it("keeps two owners of one company side by side on the same level", () => {
    const laid = layoutChain(
      chain([node("A"), node("P"), node("Q")], [edge("P", "A"), edge("Q", "A")]),
    );
    expect(position(laid, "P").y).toBe(position(laid, "Q").y);
    expect(position(laid, "P").x).not.toBe(position(laid, "Q").x);
    expect(laid.edges).toHaveLength(2);
  });

  it("draws a diamond with the shared owner once and both routes to it", () => {
    const laid = layoutChain(
      chain(
        [node("A"), node("L"), node("R"), node("TOP")],
        [edge("L", "A"), edge("R", "A"), edge("TOP", "L"), edge("TOP", "R")],
      ),
    );
    expect(laid.nodes.filter((n) => n.node.id === "TOP")).toHaveLength(1);
    expect(laid.edges.filter((e) => e.ownerId === "TOP")).toHaveLength(2);
    expect(position(laid, "TOP").y).toBeLessThan(position(laid, "L").y);
  });

  it("merges several PSC entries between the same pair into one edge", () => {
    const laid = layoutChain(
      chain(
        [node("A"), node("B")],
        [
          edge("B", "A", { natures_of_control: ["voting-rights-75-to-100-percent"], notified_on: "2018-05-01" }),
          edge("B", "A", {
            natures_of_control: [
              "voting-rights-75-to-100-percent",
              "right-to-appoint-and-remove-directors",
            ],
            notified_on: "2017-01-01",
          }),
        ],
      ),
    );
    expect(laid.edges).toHaveLength(1);
    expect(laid.edges[0].naturesOfControl).toEqual([
      "voting-rights-75-to-100-percent",
      "right-to-appoint-and-remove-directors",
    ]);
    expect(laid.edges[0].notifiedOn).toBe("2017-01-01");
  });

  it("keeps a cycle-closing edge but does not let it distort the levels", () => {
    const laid = layoutChain(
      chain(
        [node("A"), node("B")],
        [edge("B", "A"), edge("A", "B", { closes_cycle: true })],
      ),
    );
    expect(laid.edges).toHaveLength(2);
    expect(laid.edges.find((e) => e.ownerId === "A")?.closesCycle).toBe(true);
    expect(position(laid, "B").y).toBeLessThan(position(laid, "A").y);
  });

  it("does not collapse distinct nodes that share a name", () => {
    const laid = layoutChain(
      chain(
        [node("A"), node("individual:A:0", { kind: "individual", company_number: null, name: "Alex Smith" }),
         node("individual:B:0", { kind: "individual", company_number: null, name: "Alex Smith" }),
         node("B")],
        [edge("individual:A:0", "A"), edge("B", "A"), edge("individual:B:0", "B")],
      ),
    );
    expect(laid.nodes).toHaveLength(4);
  });

  it("routes an edge that skips a level around the node in between", () => {
    // C owns A directly and through B, so the C -> A edge passes B's level.
    const laid = layoutChain(
      chain([node("A"), node("B"), node("C")], [edge("B", "A"), edge("C", "B"), edge("C", "A")]),
    );
    const direct = laid.edges.find((e) => e.id === "C->A");
    const middle = position(laid, "B");
    expect(direct?.points.length).toBeGreaterThan(2);
    const inside = direct!.points.some(
      (p) =>
        p.x > middle.x && p.x < middle.x + NODE_WIDTH && p.y > middle.y && p.y < middle.y + NODE_HEIGHT,
    );
    expect(inside).toBe(false);
  });

  it("gives every laid-out edge a route and a label position, and none to a cycle edge", () => {
    const laid = layoutChain(
      chain([node("A"), node("B")], [edge("B", "A"), edge("A", "B", { closes_cycle: true })]),
    );
    const normal = laid.edges.find((e) => e.id === "B->A")!;
    expect(normal.points.length).toBeGreaterThanOrEqual(2);
    expect(Number.isFinite(normal.labelX) && Number.isFinite(normal.labelY)).toBe(true);
    expect(laid.edges.find((e) => e.id === "A->B")!.points).toEqual([]);
  });
});
