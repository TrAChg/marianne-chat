import { Minus, Plus, X } from "lucide-react";
import type { GraphEdge, GraphNode } from "../lib/graphLayout";

export const GRAPH_MIN_ZOOM = 0.7;
export const GRAPH_MAX_ZOOM = 1.6;
export const GRAPH_ZOOM_STEP = 0.15;

export type GraphSelection =
  | { type: "node"; id: string }
  | { type: "edge"; id: string }
  | null;

interface GraphInspectorProps {
  active: GraphSelection;
  isPinned: boolean;
  nodes: GraphNode[];
  edges: GraphEdge[];
  onSelectEdge: (edgeId: string) => void;
  onClearSelection: () => void;
}

function CloseButton({ onClick }: { onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label="Fermer l'inspecteur du graphe"
      className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-[2px] text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface-strong)] hover:text-[var(--mc-ink-strong)] cursor-pointer"
    >
      <X className="h-3 w-3" aria-hidden="true" />
    </button>
  );
}

function EdgeInspector({
  edge,
  isPinned,
  onClearSelection,
}: {
  edge: GraphEdge;
  isPinned: boolean;
  onClearSelection: () => void;
}) {
  return (
    <div
      role="region"
      aria-label="Détail du lien du graphe"
      className="mc-notice space-y-1.5 px-3 py-2 text-[11px]"
    >
      <div className="flex items-start justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1 font-mono">
          <span className="font-semibold text-[var(--mc-ink-strong)]">{edge.sourceLabel}</span>
          <span className="text-[var(--mc-ink-muted)]">→ {edge.relationLabel} →</span>
          <span className="font-semibold text-[var(--mc-ink-strong)]">{edge.targetLabel}</span>
          {typeof edge.evidencePage === "number" && (
            <span className="text-[var(--mc-ink-muted)]">· p. {edge.evidencePage}</span>
          )}
        </div>
        {isPinned && <CloseButton onClick={onClearSelection} />}
      </div>
      {edge.filename && (
        <div className="font-mono text-[10px] text-[var(--mc-ink-muted)]">{edge.filename}</div>
      )}
      {edge.evidenceExcerpt && (
        <p className="m-0 leading-relaxed text-[var(--mc-ink)]">« {edge.evidenceExcerpt} »</p>
      )}
    </div>
  );
}

function NodeInspector({
  node,
  edges,
  isPinned,
  onSelectEdge,
  onClearSelection,
}: {
  node: GraphNode;
  edges: GraphEdge[];
  isPinned: boolean;
  onSelectEdge: (edgeId: string) => void;
  onClearSelection: () => void;
}) {
  const incidentEdges = edges.filter(
    (edge) => edge.sourceId === node.id || edge.targetId === node.id
  );
  return (
    <div
      role="region"
      aria-label={`Détail du nœud ${node.label}`}
      className="mc-notice space-y-1.5 px-3 py-2 text-[11px]"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <strong className="font-semibold text-[var(--mc-ink-strong)]">{node.label}</strong>
          <span className="font-mono text-[10px] text-[var(--mc-ink-muted)]">
            {incidentEdges.length} {incidentEdges.length === 1 ? "relation" : "relations"}
          </span>
        </div>
        {isPinned && <CloseButton onClick={onClearSelection} />}
      </div>
      <ul className="m-0 list-none space-y-1 p-0">
        {incidentEdges.map((edge) => (
          <li key={edge.id}>
            <button
              type="button"
              onClick={() => onSelectEdge(edge.id)}
              className="flex w-full flex-wrap items-center gap-1 rounded-[2px] px-1.5 py-0.5 text-left font-mono text-[10px] text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] cursor-pointer"
            >
              <span className="font-semibold text-[var(--mc-ink-strong)]">{edge.sourceLabel}</span>
              <span className="text-[var(--mc-ink-muted)]">→ {edge.relationLabel} →</span>
              <span className="font-semibold text-[var(--mc-ink-strong)]">{edge.targetLabel}</span>
              {typeof edge.evidencePage === "number" && (
                <span className="text-[var(--mc-ink-muted)]">· p. {edge.evidencePage}</span>
              )}
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function GraphInspector({
  active,
  isPinned,
  nodes,
  edges,
  onSelectEdge,
  onClearSelection,
}: GraphInspectorProps) {
  if (!active) {
    return (
      <p className="m-0 pt-1 text-[11px] text-[var(--mc-ink-muted)]">
        Cliquez ou survolez un nœud ou un lien pour inspecter l&apos;extrait source.
      </p>
    );
  }
  if (active.type === "edge") {
    const edge = edges.find((item) => item.id === active.id);
    return edge ? (
      <EdgeInspector edge={edge} isPinned={isPinned} onClearSelection={onClearSelection} />
    ) : null;
  }
  const node = nodes.find((item) => item.id === active.id);
  return node ? (
    <NodeInspector
      node={node}
      edges={edges}
      isPinned={isPinned}
      onSelectEdge={onSelectEdge}
      onClearSelection={onClearSelection}
    />
  ) : null;
}

export function GraphToolbar({
  nodeCount,
  edgeCount,
  viewMode,
  zoom,
  onZoomIn,
  onZoomOut,
  onResetZoom,
  onChangeView,
}: {
  nodeCount: number;
  edgeCount: number;
  viewMode: "graph" | "list";
  zoom: number;
  onZoomIn: () => void;
  onZoomOut: () => void;
  onResetZoom: () => void;
  onChangeView: (mode: "graph" | "list") => void;
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2">
      <span className="font-mono text-[10px] text-[var(--mc-ink-muted)]">
        {nodeCount} {nodeCount === 1 ? "nœud" : "nœuds"} · {edgeCount}{" "}
        {edgeCount === 1 ? "lien" : "liens"}
      </span>
      <div className="flex items-center gap-1.5">
        {viewMode === "graph" && (
          <div className="inline-flex items-center rounded-[2px] bg-[var(--mc-canvas)] p-0.5">
            <button
              type="button"
              disabled={zoom <= GRAPH_MIN_ZOOM}
              onClick={onZoomOut}
              aria-label="Zoom arrière"
              className="inline-flex h-5 w-5 items-center justify-center rounded-[2px] text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
            >
              <Minus className="h-3 w-3" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={onResetZoom}
              aria-label="Réinitialiser le zoom"
              className="rounded-[2px] px-1.5 font-mono text-[10px] text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] cursor-pointer"
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              type="button"
              disabled={zoom >= GRAPH_MAX_ZOOM}
              onClick={onZoomIn}
              aria-label="Zoom avant"
              className="inline-flex h-5 w-5 items-center justify-center rounded-[2px] text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
            >
              <Plus className="h-3 w-3" aria-hidden="true" />
            </button>
          </div>
        )}
        <div
          role="group"
          aria-label="Mode d'affichage du graphe"
          className="inline-flex rounded-[2px] bg-[var(--mc-canvas)] p-0.5"
        >
          {(["graph", "list"] as const).map((mode) => (
            <button
              key={mode}
              type="button"
              aria-pressed={viewMode === mode}
              onClick={() => onChangeView(mode)}
              className={`rounded-[2px] px-2 py-0.5 text-[11px] font-medium transition-colors cursor-pointer ${
                viewMode === mode
                  ? "bg-[var(--mc-action-bg)] text-[var(--mc-action-ink)]"
                  : "text-[var(--mc-ink-muted)] hover:text-[var(--mc-ink-strong)]"
              }`}
            >
              {mode === "graph" ? "Graphe" : "Liste"}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}

export function GraphListView({ edges }: { edges: GraphEdge[] }) {
  return (
    <ul className="m-0 list-none space-y-1.5 p-0">
      {edges.map((edge) => (
        <li
          key={edge.id}
          title={edge.evidenceExcerpt}
          className="rounded-[2px] bg-[var(--mc-canvas)] px-2.5 py-2 text-[11px] leading-snug text-[var(--mc-ink)]"
        >
          <div className="flex flex-wrap items-center gap-1 font-mono">
            <span className="font-semibold text-[var(--mc-ink-strong)]">{edge.sourceLabel}</span>
            <span className="text-[var(--mc-ink-muted)]">→ {edge.relationLabel} →</span>
            <span className="font-semibold text-[var(--mc-ink-strong)]">{edge.targetLabel}</span>
            {typeof edge.evidencePage === "number" && (
              <span className="text-[var(--mc-ink-muted)]">· p. {edge.evidencePage}</span>
            )}
          </div>
          {edge.evidenceExcerpt && (
            <p className="mt-0.5 mb-0 line-clamp-2 text-[11px] text-[var(--mc-ink-muted)]">
              {edge.evidenceExcerpt}
            </p>
          )}
        </li>
      ))}
    </ul>
  );
}
