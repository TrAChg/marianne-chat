import type { GraphPathItem } from "../types/chat";

export const GRAPH_WIDTH = 680;
export const GRAPH_HEIGHT = 340;

const RELATION_LABELS: Record<string, string> = {
  co_occurs_with: "lié à",
  uses: "utilise",
  defines: "définit",
  depends_on: "dépend de",
  computes: "calcule",
  extends: "étend",
  contrasts_with: "oppose",
  part_of: "partie de",
  references: "cite",
  causes: "provoque",
  contains: "contient",
  builds_on: "s'appuie sur",
  connects_to: "relie à",
  implements: "implémente",
};

export interface GraphNode {
  id: string;
  label: string;
  shortLabel: string;
  degree: number;
  totalWeight: number;
  minHop: number;
  x: number;
  y: number;
  rx: number;
  ry: number;
  isHub: boolean;
}

export interface GraphEdge {
  id: string;
  sourceId: string;
  targetId: string;
  sourceLabel: string;
  targetLabel: string;
  relation: string;
  relationLabel: string;
  hop: number;
  weight: number;
  filename: string;
  evidencePage: number | null;
  evidenceExcerpt: string;
  evidenceChunkId: string;
  curveOffset: number;
}

export interface GraphLayoutResult {
  width: number;
  height: number;
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface EdgeGeometry {
  pathD: string;
  labelX: number;
  labelY: number;
}

export function humanizeRelation(relation: string): string {
  const normalized = relation.trim().toLowerCase();
  return RELATION_LABELS[normalized] ?? (normalized.replace(/_/g, " ") || "lié à");
}

export function truncateLabel(label: string, maxLength = 26): string {
  const clean = label.trim();
  return clean.length <= maxLength ? clean : `${clean.slice(0, maxLength - 1).trimEnd()}…`;
}

function computeNodeRadii(shortLabel: string, isHub: boolean): { rx: number; ry: number } {
  const charWidth = isHub ? 6.8 : 6.2;
  const rx = Math.max(46, Math.min(108, Math.round((shortLabel.length * charWidth) / 2 + 16)));
  return { rx, ry: isHub ? 19 : 16 };
}

function assignCurveOffsets(edges: GraphEdge[]): void {
  const pairGroups = new Map<string, GraphEdge[]>();
  for (const edge of edges) {
    const key = [edge.sourceId, edge.targetId].sort().join("::");
    const group = pairGroups.get(key) ?? [];
    group.push(edge);
    pairGroups.set(key, group);
  }
  for (const group of pairGroups.values()) {
    if (group.length <= 1) continue;
    const mid = (group.length - 1) / 2;
    group.forEach((edge, idx) => {
      edge.curveOffset = (idx - mid) * 34 * (edge.sourceId <= edge.targetId ? 1 : -1);
    });
  }
}

function extractGraphElements(graphPaths: GraphPathItem[]): {
  nodes: GraphNode[];
  edges: GraphEdge[];
} {
  const nodeMap = new Map<string, GraphNode>();
  const ensureNode = (rawLabel: string, hop: number, weight: number): GraphNode => {
    const label = rawLabel.trim();
    const id = label.toLowerCase();
    const existing = nodeMap.get(id);
    if (existing) {
      existing.degree += 1;
      existing.totalWeight += weight;
      existing.minHop = Math.min(existing.minHop, hop);
      return existing;
    }
    const created: GraphNode = {
      id,
      label,
      shortLabel: truncateLabel(label),
      degree: 1,
      totalWeight: weight,
      minHop: hop,
      x: GRAPH_WIDTH / 2,
      y: GRAPH_HEIGHT / 2,
      rx: 60,
      ry: 16,
      isHub: false,
    };
    nodeMap.set(id, created);
    return created;
  };

  const edges = graphPaths.map((path, index): GraphEdge => {
    const source = ensureNode(path.source_entity, path.hop, path.weight);
    const target = ensureNode(path.target_entity, path.hop, path.weight);
    return {
      id: `edge-${index}-${source.id}-${target.id}`,
      sourceId: source.id,
      targetId: target.id,
      sourceLabel: source.label,
      targetLabel: target.label,
      relation: path.relation,
      relationLabel: humanizeRelation(path.relation),
      hop: path.hop,
      weight: path.weight,
      filename: path.filename,
      evidencePage: path.evidence_page,
      evidenceExcerpt: path.evidence_excerpt,
      evidenceChunkId: path.evidence_chunk_id,
      curveOffset: 0,
    };
  });

  const nodes = Array.from(nodeMap.values()).sort(
    (a, b) =>
      b.degree - a.degree ||
      b.totalWeight - a.totalWeight ||
      a.minHop - b.minHop ||
      a.label.localeCompare(b.label)
  );
  const maxDegree = nodes[0]?.degree ?? 0;
  for (const node of nodes) {
    node.isHub = nodes.length >= 3 && maxDegree >= 2 && node.degree === maxDegree;
    Object.assign(node, computeNodeRadii(node.shortLabel, node.isHub));
  }
  assignCurveOffsets(edges);
  return { nodes, edges };
}

function assignInitialPositions(nodes: GraphNode[]): void {
  if (nodes.length === 0) return;
  const cx = GRAPH_WIDTH / 2;
  const cy = GRAPH_HEIGHT / 2;
  if (nodes.length === 1) {
    nodes[0].x = cx;
    nodes[0].y = cy;
    return;
  }
  if (nodes.length === 2) {
    nodes[0].x = cx - 165;
    nodes[0].y = cy;
    nodes[1].x = cx + 165;
    nodes[1].y = cy;
    return;
  }
  const hasCenterHub = nodes[0].degree >= 2;
  if (hasCenterHub) {
    nodes[0].x = cx;
    nodes[0].y = cy;
  }
  const ringNodes = hasCenterHub ? nodes.slice(1) : nodes;
  const radiusX = Math.min(225, 130 + ringNodes.length * 14);
  const radiusY = Math.min(122, 85 + ringNodes.length * 7);
  ringNodes.forEach((node, idx) => {
    const angle = -Math.PI / 2 + (2 * Math.PI * idx) / ringNodes.length;
    node.x = cx + Math.cos(angle) * radiusX;
    node.y = cy + Math.sin(angle) * radiusY;
  });
}

function applyRelaxationStep(
  nodes: GraphNode[],
  edges: GraphEdge[],
  nodeById: Map<string, GraphNode>
): void {
  const dispX = new Map(nodes.map((n) => [n.id, 0]));
  const dispY = new Map(nodes.map((n) => [n.id, 0]));

  for (let i = 0; i < nodes.length; i += 1) {
    for (let j = i + 1; j < nodes.length; j += 1) {
      const a = nodes[i];
      const b = nodes[j];
      const dx = b.x - a.x || (i % 2 === 0 ? 1 : -1);
      const dy = b.y - a.y || (j % 2 === 0 ? 1 : -1);
      const overlapX = a.rx + b.rx + 28 - Math.abs(dx);
      const overlapY = a.ry + b.ry + 24 - Math.abs(dy);
      if (overlapX > 0 && overlapY > 0) {
        const pushX = Math.sign(dx) * overlapX * 0.32;
        const pushY = Math.sign(dy) * overlapY * 0.38;
        dispX.set(a.id, (dispX.get(a.id) ?? 0) - pushX);
        dispY.set(a.id, (dispY.get(a.id) ?? 0) - pushY);
        dispX.set(b.id, (dispX.get(b.id) ?? 0) + pushX);
        dispY.set(b.id, (dispY.get(b.id) ?? 0) + pushY);
      }
    }
  }

  for (const edge of edges) {
    const a = nodeById.get(edge.sourceId);
    const b = nodeById.get(edge.targetId);
    if (!a || !b || a.id === b.id) continue;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const dist = Math.hypot(dx, dy) || 1;
    const delta = (dist - Math.max(150, a.rx + b.rx + 56)) * 0.04;
    const fx = (dx / dist) * delta;
    const fy = (dy / dist) * delta;
    dispX.set(a.id, (dispX.get(a.id) ?? 0) + fx);
    dispY.set(a.id, (dispY.get(a.id) ?? 0) + fy);
    dispX.set(b.id, (dispX.get(b.id) ?? 0) - fx);
    dispY.set(b.id, (dispY.get(b.id) ?? 0) - fy);
  }

  nodes.forEach((node, index) => {
    const gravity = index === 0 && node.isHub ? 0.14 : 0.025;
    const dx = (dispX.get(node.id) ?? 0) + (GRAPH_WIDTH / 2 - node.x) * gravity;
    const dy = (dispY.get(node.id) ?? 0) + (GRAPH_HEIGHT / 2 - node.y) * gravity;
    node.x = Math.max(node.rx + 18, Math.min(GRAPH_WIDTH - node.rx - 18, node.x + dx));
    node.y = Math.max(node.ry + 18, Math.min(GRAPH_HEIGHT - node.ry - 18, node.y + dy));
  });
}

export function buildGraphLayout(graphPaths: GraphPathItem[]): GraphLayoutResult {
  const { nodes, edges } = extractGraphElements(graphPaths);
  assignInitialPositions(nodes);
  if (nodes.length > 2) {
    const nodeById = new Map(nodes.map((node) => [node.id, node]));
    for (let step = 0; step < 36; step += 1) {
      applyRelaxationStep(nodes, edges, nodeById);
    }
  }
  return { width: GRAPH_WIDTH, height: GRAPH_HEIGHT, nodes, edges };
}

function pillBoundaryDistance(ux: number, uy: number, node: GraphNode, pad: number): number {
  const tx = ux !== 0 ? (node.rx + pad) / Math.abs(ux) : Infinity;
  const ty = uy !== 0 ? (node.ry + pad) / Math.abs(uy) : Infinity;
  return Math.min(tx, ty);
}

function trimToPillBoundary(fromX: number, fromY: number, target: GraphNode, pad: number) {
  const dx = target.x - fromX;
  const dy = target.y - fromY;
  const dist = Math.hypot(dx, dy);
  if (dist < 1) return { x: target.x, y: target.y };
  const ux = dx / dist;
  const uy = dy / dist;
  const scale = Math.min(pillBoundaryDistance(ux, uy, target, pad), Math.max(0, dist - 2));
  return { x: target.x - ux * scale, y: target.y - uy * scale };
}

export function computeEdgeGeometry(
  edge: GraphEdge,
  nodeById: Map<string, GraphNode>
): EdgeGeometry | null {
  const source = nodeById.get(edge.sourceId);
  const target = nodeById.get(edge.targetId);
  if (!source || !target) return null;

  if (source.id === target.id) {
    const loopY = source.y - source.ry - 28;
    return {
      pathD: `M ${source.x - 14} ${source.y - source.ry - 2} C ${source.x - 28} ${loopY}, ${source.x + 28} ${loopY}, ${source.x + 14} ${source.y - source.ry - 6}`,
      labelX: source.x,
      labelY: loopY - 4,
    };
  }

  const dx = target.x - source.x;
  const dy = target.y - source.y;
  const dist = Math.hypot(dx, dy) || 1;
  const ux = dx / dist;
  const uy = dy / dist;
  const sourceExit = pillBoundaryDistance(ux, uy, source, 3);
  const targetExit = pillBoundaryDistance(ux, uy, target, 7);
  const midOffset =
    sourceExit + targetExit < dist ? (dist + sourceExit - targetExit) / 2 : dist / 2;
  const ctrlX = source.x + ux * midOffset - uy * edge.curveOffset;
  const ctrlY = source.y + uy * midOffset + ux * edge.curveOffset;
  const start = trimToPillBoundary(ctrlX, ctrlY, source, 3);
  const end = trimToPillBoundary(ctrlX, ctrlY, target, 7);
  const pathD =
    edge.curveOffset === 0
      ? `M ${start.x.toFixed(1)} ${start.y.toFixed(1)} L ${end.x.toFixed(1)} ${end.y.toFixed(1)}`
      : `M ${start.x.toFixed(1)} ${start.y.toFixed(1)} Q ${ctrlX.toFixed(1)} ${ctrlY.toFixed(1)} ${end.x.toFixed(1)} ${end.y.toFixed(1)}`;

  return {
    pathD,
    labelX: 0.25 * start.x + 0.5 * ctrlX + 0.25 * end.x,
    labelY: 0.25 * start.y + 0.5 * ctrlY + 0.25 * end.y,
  };
}
