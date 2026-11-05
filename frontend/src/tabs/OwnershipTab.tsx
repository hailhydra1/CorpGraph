import {
  Background,
  Controls,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useMemo } from "react";
import { Link } from "react-router-dom";

import { api } from "../api";
import { Async } from "../components/Async";
import { RoutedEdge, type RoutedEdgeData } from "../components/RoutedEdge";
import { StatusBadge } from "../components/StatusBadge";
import { describeControl, humanise } from "../format";
import { useAsync } from "../hooks";
import { layoutChain, NODE_HEIGHT, NODE_WIDTH } from "../ownershipLayout";
import type { NodeKind, OwnershipChain, OwnershipNode } from "../types";

const KIND_LABEL: Record<NodeKind, string> = {
  company: "UK company",
  individual: "Individual",
  legal_person: "Legal person",
  super_secure: "Protected identity",
  external: "Outside the UK register",
  other: "Other",
};

interface CardData extends Record<string, unknown> {
  node: OwnershipNode;
  isRoot: boolean;
}

function OwnerCard({ data }: NodeProps<Node<CardData>>) {
  const { node, isRoot } = data;
  const name = node.name ?? "Name withheld";
  return (
    <div className={`owner-card kind-${node.kind}${isRoot ? " root" : ""}`}>
      <Handle type="target" position={Position.Top} isConnectable={false} />
      <div className="owner-kind">{KIND_LABEL[node.kind]}</div>
      <div className="owner-name" title={name}>
        {node.kind === "company" && node.company_number && !isRoot ? (
          <Link to={`/company/${node.company_number}/ownership`}>{name}</Link>
        ) : (
          name
        )}
      </div>
      <div className="owner-meta">
        {node.company_number && <span>{node.company_number} </span>}
        {node.kind === "company" && <StatusBadge status={node.status} />}
        {node.kind === "external" && (
          <span>{[node.place_registered, node.country].filter(Boolean).join(", ") || "location not given"}</span>
        )}
      </div>
      {node.stop_reason === "max_depth" && <div className="owner-flag">Climb stopped: depth limit</div>}
      {node.stop_reason === "no_active_psc" && (
        <div className="owner-flag" title={node.statements.join("\n")}>
          {node.statements.length ? node.statements[0] : "No active person with significant control"}
        </div>
      )}
      {node.note && <div className="owner-flag">{node.note}</div>}
      <Handle type="source" position={Position.Bottom} isConnectable={false} />
    </div>
  );
}

const nodeTypes = { owner: OwnerCard };
const edgeTypes = { routed: RoutedEdge };

function toFlow(chain: OwnershipChain): { nodes: Node<CardData>[]; edges: Edge[] } {
  const laid = layoutChain(chain);
  return {
    nodes: laid.nodes.map((n) => ({
      id: n.node.id,
      type: "owner",
      position: { x: n.x, y: n.y },
      data: { node: n.node, isRoot: n.isRoot },
      width: NODE_WIDTH,
      height: NODE_HEIGHT,
    })),
    edges: laid.edges.map((e): Edge => {
      const label = describeControl(e.naturesOfControl);
      const common = { id: e.id, source: e.ownerId, target: e.ownedId, markerEnd: { type: MarkerType.ArrowClosed } };
      // Most edges follow dagre's route. One that closes a cycle is not part of the layout, so it
      // is drawn as a plain dashed curve with React Flow's own label.
      if (e.closesCycle) {
        return {
          ...common,
          label: `${label} (closes a loop)`,
          style: { strokeDasharray: "6 4" },
          labelStyle: { fontSize: 11 },
        };
      }
      const data: RoutedEdgeData = { points: e.points, labelX: e.labelX, labelY: e.labelY, label };
      return { ...common, type: "routed", data };
    }),
  };
}

export function OwnershipTab({ number }: { number: string }) {
  const chain = useAsync(() => api.ownership(number), number);
  return (
    <Async state={chain} what="ownership chain">
      {(data) => <Chain chain={data} />}
    </Async>
  );
}

function Chain({ chain }: { chain: OwnershipChain }) {
  const flow = useMemo(() => toFlow(chain), [chain]);
  const root = chain.nodes.find((n) => n.id === chain.root_id);
  const tops = chain.nodes.filter((n) => !chain.edges.some((e) => e.owned_id === n.id));
  const ultimate = tops.filter((n) => n.id !== chain.root_id);

  return (
    <div>
      <p className="muted">
        Active persons with significant control, followed upwards through UK companies (up to{" "}
        {chain.max_depth} levels). Arrows point from owner to owned company; the company you are
        viewing is outlined. Ownership before 2016 is not on this register.
      </p>
      {chain.edges.length === 0 && root ? (
        <p className="notice">
          {root.statements.length
            ? `Companies House shows no active PSC. Statement: ${root.statements.join("; ")}`
            : "Companies House shows no active person with significant control for this company."}
        </p>
      ) : (
        <>
          <div className="flow">
            <ReactFlow
              nodes={flow.nodes}
              edges={flow.edges}
              nodeTypes={nodeTypes}
              edgeTypes={edgeTypes}
              fitView
              fitViewOptions={{ maxZoom: 1 }}
              minZoom={0.2}
              nodesConnectable={false}
              proOptions={{ hideAttribution: true }}
            >
              <Background />
              <Controls showInteractive={false} />
            </ReactFlow>
          </div>
          {ultimate.length > 0 && (
            <p>
              <strong>Top of the chain:</strong>{" "}
              {ultimate.map((n) => `${n.name ?? "Name withheld"} (${humanise(n.kind)})`).join("; ")}
            </p>
          )}
        </>
      )}
    </div>
  );
}
