import dagre from "@dagrejs/dagre";

import { describeControl } from "./format";
import type { OwnershipChain, OwnershipNode } from "./types";

export const NODE_WIDTH = 250;
export const NODE_HEIGHT = 84;
// Rough size of an edge label at the font size used, so dagre can make room for it.
const LABEL_CHAR_WIDTH = 6;
const LABEL_HEIGHT = 20;

export interface LaidOutNode {
  node: OwnershipNode;
  isRoot: boolean;
  x: number;
  y: number;
}

export interface Point {
  x: number;
  y: number;
}

export interface LaidOutEdge {
  id: string;
  ownerId: string;
  ownedId: string;
  /** Raw Companies House codes of every relationship between this owner and this company. */
  naturesOfControl: string[];
  notifiedOn: string | null;
  closesCycle: boolean;
  /**
   * The route from owner to owned, in the same coordinates as the nodes. An edge that skips a
   * level is routed around the nodes in between. Empty for an edge that closes a cycle, which is
   * not part of the layout: draw those directly.
   */
  points: Point[];
  /** Where to put the label: dagre reserves room for it on the route. */
  labelX: number;
  labelY: number;
}

export interface LaidOutChain {
  nodes: LaidOutNode[];
  edges: LaidOutEdge[];
}

/**
 * Positions the ownership graph with owners above the companies they control, so the company
 * being viewed sits at the bottom and the chain reads upwards to its ultimate owners.
 *
 * Several PSC entries between the same two nodes become one edge carrying all their natures of
 * control, so the picture shows each relationship once.
 */
export function layoutChain(chain: OwnershipChain): LaidOutChain {
  const edges = mergeEdges(chain);

  const graph = new dagre.graphlib.Graph();
  graph.setGraph({ rankdir: "TB", nodesep: 40, edgesep: 20, ranksep: 90, marginx: 20, marginy: 20 });
  graph.setDefaultEdgeLabel(() => ({}));
  for (const node of chain.nodes) {
    graph.setNode(node.id, { width: NODE_WIDTH, height: NODE_HEIGHT });
  }
  for (const edge of edges) {
    // An edge that closes a cycle would point back down the chain; dagre copes with cycles but
    // the layout is steadier without them, and the edge is still drawn.
    if (edge.closesCycle) continue;
    // Giving the edge its label's size makes dagre keep the label clear of the nodes.
    const label = describeControl(edge.naturesOfControl);
    graph.setEdge(edge.ownerId, edge.ownedId, {
      width: label.length * LABEL_CHAR_WIDTH + 14,
      height: LABEL_HEIGHT,
      labelpos: "c",
    });
  }
  dagre.layout(graph);

  return {
    nodes: chain.nodes.map((node) => {
      const placed = graph.node(node.id);
      return {
        node,
        isRoot: node.id === chain.root_id,
        // dagre gives the centre; React Flow wants the top-left corner.
        x: placed.x - NODE_WIDTH / 2,
        y: placed.y - NODE_HEIGHT / 2,
      };
    }),
    edges: edges.map((edge) => {
      const routed = edge.closesCycle ? undefined : graph.edge(edge.ownerId, edge.ownedId);
      return {
        ...edge,
        points: routed?.points ?? [],
        labelX: routed?.x ?? 0,
        labelY: routed?.y ?? 0,
      };
    }),
  };
}

type MergedEdge = Omit<LaidOutEdge, "points" | "labelX" | "labelY">;

function mergeEdges(chain: OwnershipChain): MergedEdge[] {
  const merged = new Map<string, MergedEdge>();
  for (const edge of chain.edges) {
    const id = `${edge.owner_id}->${edge.owned_id}`;
    const existing = merged.get(id);
    if (!existing) {
      merged.set(id, {
        id,
        ownerId: edge.owner_id,
        ownedId: edge.owned_id,
        naturesOfControl: [...edge.natures_of_control],
        notifiedOn: edge.notified_on,
        closesCycle: edge.closes_cycle,
      });
      continue;
    }
    for (const code of edge.natures_of_control) {
      if (!existing.naturesOfControl.includes(code)) existing.naturesOfControl.push(code);
    }
    existing.closesCycle ||= edge.closes_cycle;
    // Keep the earliest notification date when there are several.
    if (edge.notified_on && (!existing.notifiedOn || edge.notified_on < existing.notifiedOn)) {
      existing.notifiedOn = edge.notified_on;
    }
  }
  return [...merged.values()];
}
