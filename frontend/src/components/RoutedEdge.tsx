import { BaseEdge, EdgeLabelRenderer, type Edge, type EdgeProps } from "@xyflow/react";

import type { Point } from "../ownershipLayout";

export type RoutedEdgeData = {
  points: Point[];
  labelX: number;
  labelY: number;
  label: string;
} & Record<string, unknown>;

/** A smooth path through the points: each point is a control point, curving between midpoints. */
export function smoothPath(points: Point[]): string {
  if (points.length < 2) return "";
  const [first, ...rest] = points;
  let d = `M ${first.x},${first.y}`;
  for (let i = 0; i < rest.length - 1; i++) {
    const control = rest[i];
    const next = rest[i + 1];
    d += ` Q ${control.x},${control.y} ${(control.x + next.x) / 2},${(control.y + next.y) / 2}`;
  }
  const last = rest[rest.length - 1];
  return `${d} L ${last.x},${last.y}`;
}

/** An edge drawn along the route dagre computed, so it goes around nodes rather than through them. */
export function RoutedEdge({ data, markerEnd, style }: EdgeProps<Edge<RoutedEdgeData>>) {
  if (!data) return null;
  return (
    <>
      <BaseEdge path={smoothPath(data.points)} markerEnd={markerEnd} style={style} />
      <EdgeLabelRenderer>
        <div
          className="edge-label nodrag nopan"
          style={{ transform: `translate(-50%, -50%) translate(${data.labelX}px, ${data.labelY}px)` }}
        >
          {data.label}
        </div>
      </EdgeLabelRenderer>
    </>
  );
}
