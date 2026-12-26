import {
  type Dispatch,
  type KeyboardEvent,
  type MouseEvent,
  type SetStateAction,
  useId,
  useMemo,
  useState,
} from "react";
import {
  buildGraphLayout,
  computeEdgeGeometry,
  type GraphEdge,
  type GraphNode,
} from "../lib/graphLayout";
import type { GraphPathItem } from "../types/chat";
import {
  GRAPH_MAX_ZOOM,
  GRAPH_MIN_ZOOM,
  GRAPH_ZOOM_STEP,
  GraphInspector,
  GraphListView,
  GraphToolbar,
  type GraphSelection,
} from "./GraphInspector";

interface GraphVisualizationProps {
  graphPaths: GraphPathItem[];
}

function isEdgeHighlighted(edge: GraphEdge, active: GraphSelection): boolean {
  if (!active) return true;
  return active.type === "edge"
    ? edge.id === active.id
    : edge.sourceId === active.id || edge.targetId === active.id;
}

function isNodeHighlighted(
  node: GraphNode,
  active: GraphSelection,
  edges: GraphEdge[]
): boolean {
  if (!active) return true;
  if (active.type === "node") {
    return (
      node.id === active.id ||
      edges.some(
        (e) =>
          (e.sourceId === active.id && e.targetId === node.id) ||
          (e.targetId === active.id && e.sourceId === node.id)
      )
    );
  }
  const activeEdge = edges.find((edge) => edge.id === active.id);
  return activeEdge ? activeEdge.sourceId === node.id || activeEdge.targetId === node.id : false;
}

function buildInteractiveGroupProps(params: {
  ariaLabel: string;
  isSelected: boolean;
  opacity: number;
  hoverTarget: NonNullable<GraphSelection>;
  onActivate: () => void;
  onHover: Dispatch<SetStateAction<GraphSelection>>;
}) {
  const clearHover = () =>
    params.onHover((prev) =>
      prev?.type === params.hoverTarget.type && prev.id === params.hoverTarget.id ? null : prev
    );

  return {
    role: "button" as const,
    tabIndex: 0,
    "aria-label": params.ariaLabel,
    "aria-pressed": params.isSelected,
    opacity: params.opacity,
    className: "cursor-pointer",
    onClick: (e: MouseEvent<SVGGElement>) => {
      e.stopPropagation();
      params.onActivate();
    },
    onKeyDown: (e: KeyboardEvent<SVGGElement>) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        params.onActivate();
      }
    },
    onMouseEnter: () => params.onHover(params.hoverTarget),
    onMouseLeave: clearHover,
    onFocus: () => params.onHover(params.hoverTarget),
    onBlur: clearHover,
  };
}

function GraphEdgeItem({
  edge,
  nodeById,
  active,
  selection,
  arrowMutedId,
  arrowStrongId,
  onToggle,
  onHover,
}: {
  edge: GraphEdge;
  nodeById: Map<string, GraphNode>;
  active: GraphSelection;
  selection: GraphSelection;
  arrowMutedId: string;
  arrowStrongId: string;
  onToggle: (id: string) => void;
  onHover: Dispatch<SetStateAction<GraphSelection>>;
}) {
  const geometry = computeEdgeGeometry(edge, nodeById);
  if (!geometry) return null;
  const highlighted = isEdgeHighlighted(edge, active);
  const isSelected = selection?.type === "edge" && selection.id === edge.id;
  const labelHalfW = Math.max(24, edge.relationLabel.length * 3.3 + 8);
  const groupProps = buildInteractiveGroupProps({
    ariaLabel: `Lien ${edge.sourceLabel} ${edge.relationLabel} ${edge.targetLabel}`,
    isSelected,
    opacity: highlighted ? 1 : 0.22,
    hoverTarget: { type: "edge", id: edge.id },
    onActivate: () => onToggle(edge.id),
    onHover,
  });

  return (
    <g {...groupProps}>
      <title>{`${edge.sourceLabel} → ${edge.relationLabel} → ${edge.targetLabel}`}</title>
      <path d={geometry.pathD} fill="none" stroke="transparent" strokeWidth={14} />
      <path
        d={geometry.pathD}
        fill="none"
        stroke={active && highlighted ? "var(--mc-ink-strong)" : "var(--mc-ink-muted)"}
        strokeWidth={isSelected ? 2.2 : active && highlighted ? 1.8 : 1.25}
        markerEnd={`url(#${active && highlighted ? arrowStrongId : arrowMutedId})`}
      />
      <rect
        x={geometry.labelX - labelHalfW}
        y={geometry.labelY - 8}
        width={labelHalfW * 2}
        height={16}
        rx={2}
        fill={isSelected ? "var(--mc-action-bg)" : "var(--mc-canvas)"}
      />
      <text
        x={geometry.labelX}
        y={geometry.labelY + 3.5}
        textAnchor="middle"
        fontSize={10}
        fontFamily="var(--mc-font-mono)"
        fill={isSelected ? "var(--mc-action-ink)" : "var(--mc-ink-muted)"}
      >
        {edge.relationLabel}
      </text>
    </g>
  );
}

function GraphNodeItem({
  node,
  edges,
  active,
  selection,
  onToggle,
  onHover,
}: {
  node: GraphNode;
  edges: GraphEdge[];
  active: GraphSelection;
  selection: GraphSelection;
  onToggle: (id: string) => void;
  onHover: Dispatch<SetStateAction<GraphSelection>>;
}) {
  const highlighted = isNodeHighlighted(node, active, edges);
  const isSelected = selection?.type === "node" && selection.id === node.id;
  const isFocused = active?.type === "node" && active.id === node.id;
  const groupProps = buildInteractiveGroupProps({
    ariaLabel: `Nœud ${node.label}`,
    isSelected,
    opacity: highlighted ? 1 : 0.25,
    hoverTarget: { type: "node", id: node.id },
    onActivate: () => onToggle(node.id),
    onHover,
  });

  return (
    <g {...groupProps}>
      {node.shortLabel !== node.label && <title>{node.label}</title>}
      <rect
        x={node.x - node.rx}
        y={node.y - node.ry}
        width={node.rx * 2}
        height={node.ry * 2}
        rx={node.ry}
        fill={
          isSelected
            ? "var(--mc-action-bg)"
            : isFocused
              ? "var(--mc-surface-strong)"
              : "var(--mc-surface)"
        }
        stroke={
          isSelected
            ? "var(--mc-action-bg)"
            : isFocused || node.isHub
              ? "var(--mc-ink-strong)"
              : "var(--mc-ink-muted)"
        }
        strokeWidth={isSelected || isFocused ? 1.8 : node.isHub ? 1.6 : 1}
      />
      <text
        x={node.x}
        y={node.y + 4}
        textAnchor="middle"
        fontSize={node.isHub ? 11.5 : 10.5}
        fontWeight={node.isHub || isSelected ? 700 : 500}
        fontFamily="var(--mc-font-sans)"
        fill={isSelected ? "var(--mc-action-ink)" : "var(--mc-ink-strong)"}
      >
        {node.shortLabel}
      </text>
    </g>
  );
}

export function GraphVisualization({ graphPaths }: GraphVisualizationProps) {
  const [viewMode, setViewMode] = useState<"graph" | "list">("graph");
  const [zoom, setZoom] = useState(1);
  const [selection, setSelection] = useState<GraphSelection>(null);
  const [hovered, setHovered] = useState<GraphSelection>(null);
  const markerPrefix = useId().replace(/:/g, "");

  const layout = useMemo(() => buildGraphLayout(graphPaths), [graphPaths]);
  const nodeById = useMemo(
    () => new Map(layout.nodes.map((node) => [node.id, node])),
    [layout.nodes]
  );

  const active = selection ?? hovered;
  const zoomPercent = Math.round(zoom * 100);
  const arrowMutedId = `${markerPrefix}-arrow-muted`;
  const arrowStrongId = `${markerPrefix}-arrow-strong`;

  const toggleNode = (id: string) =>
    setSelection((prev) => (prev?.type === "node" && prev.id === id ? null : { type: "node", id }));
  const toggleEdge = (id: string) =>
    setSelection((prev) => (prev?.type === "edge" && prev.id === id ? null : { type: "edge", id }));

  return (
    <div className="mt-2 space-y-2 border-t border-[var(--mc-surface-active)] pt-2">
      <GraphToolbar
        nodeCount={layout.nodes.length}
        edgeCount={layout.edges.length}
        viewMode={viewMode}
        zoom={zoom}
        onZoomOut={() =>
          setZoom((z) => Math.max(GRAPH_MIN_ZOOM, Number((z - GRAPH_ZOOM_STEP).toFixed(2))))
        }
        onZoomIn={() =>
          setZoom((z) => Math.min(GRAPH_MAX_ZOOM, Number((z + GRAPH_ZOOM_STEP).toFixed(2))))
        }
        onResetZoom={() => setZoom(1)}
        onChangeView={setViewMode}
      />
      {viewMode === "list" ? (
        <GraphListView edges={layout.edges} />
      ) : (
        <>
          <div className="max-h-[360px] overflow-auto rounded-[2px] bg-[var(--mc-canvas)]">
            <svg
              role="group"
              aria-label={`Graphe de connaissances : ${layout.nodes.length} nœuds et ${layout.edges.length} liens`}
              viewBox={`0 0 ${layout.width} ${layout.height}`}
              style={{ width: `${zoomPercent}%` }}
              className="mx-auto block h-auto max-w-none select-none"
              onClick={() => setSelection(null)}
            >
              <defs>
                <marker id={arrowMutedId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--mc-ink-muted)" />
                </marker>
                <marker id={arrowStrongId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--mc-ink-strong)" />
                </marker>
              </defs>
              <g>
                {layout.edges.map((edge) => (
                  <GraphEdgeItem
                    key={edge.id}
                    edge={edge}
                    nodeById={nodeById}
                    active={active}
                    selection={selection}
                    arrowMutedId={arrowMutedId}
                    arrowStrongId={arrowStrongId}
                    onToggle={toggleEdge}
                    onHover={setHovered}
                  />
                ))}
              </g>
              <g>
                {layout.nodes.map((node) => (
                  <GraphNodeItem
                    key={node.id}
                    node={node}
                    edges={layout.edges}
                    active={active}
                    selection={selection}
                    onToggle={toggleNode}
                    onHover={setHovered}
                  />
                ))}
              </g>
            </svg>
          </div>
          <GraphInspector
            active={active}
            isPinned={selection !== null}
            nodes={layout.nodes}
            edges={layout.edges}
            onSelectEdge={(edgeId) => setSelection({ type: "edge", id: edgeId })}
            onClearSelection={() => setSelection(null)}
          />
        </>
      )}
    </div>
  );
}
