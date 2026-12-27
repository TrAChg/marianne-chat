import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from app.services.graph_candidates import tokenize
from app.services.graph_extractor import (
    GENERIC_DF_MIN_CHUNKS,
    GENERIC_DF_RATIO,
    ExtractedEntity,
    ExtractedGraph,
    GraphChunk,
)
from app.services.toc_detection import is_toc_like_chunk

MAX_STRUCTURAL_NODES = 120
MAX_STRUCTURAL_EDGES = 200
MAX_MACRO_EDGES = 40
MAX_CONCEPTS_PER_UNIT = 25
MIN_SHARED_CONCEPTS = 2


@dataclass(frozen=True)
class OutlineEntry:
    level: int
    title: str
    page: int


@dataclass(frozen=True)
class StructuralNode:
    key: str
    name: str
    canonical_name: str
    entity_type: str
    level: int
    start_page: int
    end_page: int
    chunk_id: str


@dataclass(frozen=True)
class StructuralEdge:
    source_key: str
    target_key: str
    relation: str
    weight: float
    chunk_id: str
    page_number: int | None
    excerpt: str


@dataclass(frozen=True)
class OutlineGraph:
    nodes: list[StructuralNode]
    edges: list[StructuralEdge]


def parse_outline_entries(outline_json: str | None) -> list[OutlineEntry]:
    if not outline_json:
        return []
    try:
        raw = json.loads(outline_json)
    except json.JSONDecodeError:
        return []
    if not isinstance(raw, list):
        return []
    entries: list[OutlineEntry] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()
        level = item.get("level")
        page = item.get("page")
        if title and isinstance(level, int) and isinstance(page, int) and level >= 1 and page >= 1:
            entries.append(OutlineEntry(level=min(level, 3), title=title[:200], page=page))
    return entries


def _entity_type_for_level(level: int) -> str:
    if level <= 1:
        return "part"
    if level == 2:
        return "chapter"
    return "section"


def _select_bounded_entries(entries: list[OutlineEntry]) -> list[OutlineEntry]:
    if len(entries) <= MAX_STRUCTURAL_NODES:
        return entries
    kept_indices: set[int] = set()
    for target_level in (1, 2, 3):
        for idx, entry in enumerate(entries):
            if entry.level == target_level:
                kept_indices.add(idx)
                if len(kept_indices) >= MAX_STRUCTURAL_NODES:
                    break
        if len(kept_indices) >= MAX_STRUCTURAL_NODES:
            break
    return [entries[idx] for idx in sorted(kept_indices)]


def _compute_page_ranges(entries: list[OutlineEntry], max_page: int) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for idx, entry in enumerate(entries):
        end_page = max_page
        for nxt in entries[idx + 1 :]:
            if nxt.level <= entry.level:
                end_page = max(entry.page, nxt.page - 1) if nxt.page > entry.page else entry.page
                break
        ranges.append((entry.page, max(entry.page, end_page)))
    return ranges


def _find_representative_chunk(
    chunks: Sequence[GraphChunk],
    start_page: int,
    end_page: int,
) -> GraphChunk | None:
    if not chunks:
        return None
    exact = [c for c in chunks if c.page_number == start_page and not is_toc_like_chunk(c.content)]
    if exact:
        return exact[0]
    in_range = [
        c
        for c in chunks
        if c.page_number is not None
        and start_page <= c.page_number <= end_page
        and not is_toc_like_chunk(c.content)
    ]
    if in_range:
        return in_range[0]
    any_in_range = [
        c for c in chunks if c.page_number is not None and start_page <= c.page_number <= end_page
    ]
    return any_in_range[0] if any_in_range else chunks[0]


def _build_hierarchy_edges(nodes: list[StructuralNode]) -> list[StructuralEdge]:
    edges: list[StructuralEdge] = []
    last_part: StructuralNode | None = None
    last_chapter: StructuralNode | None = None
    for node in nodes:
        if node.level == 1:
            last_part = node
            last_chapter = None
            continue
        parent = last_part if node.level == 2 else (last_chapter or last_part)
        if node.level == 2:
            last_chapter = node
        if parent is None:
            continue
        edges.append(
            StructuralEdge(
                source_key=parent.key,
                target_key=node.key,
                relation="contains",
                weight=5.0 if node.level == 2 else 3.5,
                chunk_id=node.chunk_id,
                page_number=node.start_page,
                excerpt=f"{parent.name} contient {node.name} (p. {node.start_page}).",
            )
        )
        if len(edges) >= MAX_STRUCTURAL_EDGES:
            break
    return edges


def _unit_concepts(
    unit: StructuralNode,
    chunks: Sequence[GraphChunk],
    entities_by_chunk: dict[str, list[ExtractedEntity]],
) -> tuple[dict[str, tuple[str, int]], dict[str, str]]:
    unit_chunk_ids = [
        c.chunk_id
        for c in chunks
        if c.page_number is not None
        and unit.start_page <= c.page_number <= unit.end_page
        and not is_toc_like_chunk(c.content)
    ]
    counts: dict[str, int] = defaultdict(int)
    display_names: dict[str, str] = {}
    best_chunk_for_concept: dict[str, str] = {}
    for cid in unit_chunk_ids:
        for ent in entities_by_chunk.get(cid, ()):
            counts[ent.canonical_name] += 1
            display_names.setdefault(ent.canonical_name, ent.name)
            best_chunk_for_concept.setdefault(ent.canonical_name, cid)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:MAX_CONCEPTS_PER_UNIT]
    return (
        {canon: (display_names[canon], count) for canon, count in ranked},
        best_chunk_for_concept,
    )


def _build_macro_links(
    nodes: list[StructuralNode],
    chunks: Sequence[GraphChunk],
    graph: ExtractedGraph,
) -> list[StructuralEdge]:
    parts = [n for n in nodes if n.entity_type == "part"]
    units = parts if len(parts) >= 2 else [n for n in nodes if n.entity_type == "chapter"]
    if len(units) < 2 or not graph.entities:
        return []

    usable_chunks = [c for c in chunks if not is_toc_like_chunk(c.content)]
    max_df = (
        max(3, int(len(usable_chunks) * GENERIC_DF_RATIO))
        if len(usable_chunks) >= GENERIC_DF_MIN_CHUNKS
        else len(usable_chunks) + 1
    )
    entities_by_chunk: dict[str, list[ExtractedEntity]] = defaultdict(list)
    for ent in graph.entities:
        if len(ent.chunk_ids) > max_df:
            continue
        for cid in ent.chunk_ids:
            entities_by_chunk[cid].append(ent)

    chunk_page_by_id = {c.chunk_id: c.page_number for c in chunks}
    unit_maps = [_unit_concepts(u, chunks, entities_by_chunk) for u in units]

    candidates: list[StructuralEdge] = []
    for j in range(1, len(units)):
        later = units[j]
        later_concepts, later_chunks = unit_maps[j]
        per_later: list[StructuralEdge] = []
        for i in range(j):
            earlier = units[i]
            earlier_concepts, _ = unit_maps[i]
            shared = [c for c in later_concepts if c in earlier_concepts]
            if len(shared) < MIN_SHARED_CONCEPTS:
                continue
            shared.sort(
                key=lambda c: -(later_concepts[c][1] + earlier_concepts[c][1]),
            )
            top_names = [later_concepts[c][0] for c in shared[:5]]
            ev_chunk_id = later_chunks.get(shared[0], later.chunk_id)
            ev_page = chunk_page_by_id.get(ev_chunk_id) or later.start_page
            relation = "builds_on" if later.start_page > earlier.start_page else "connects_to"
            excerpt = (
                f"{later.name} s'appuie sur {earlier.name} via : "
                f"{', '.join(top_names)} (p. {ev_page})."
            )
            per_later.append(
                StructuralEdge(
                    source_key=later.key,
                    target_key=earlier.key,
                    relation=relation,
                    weight=round(4.0 + len(shared) * 1.5, 3),
                    chunk_id=ev_chunk_id,
                    page_number=ev_page,
                    excerpt=excerpt,
                )
            )
        per_later.sort(key=lambda e: -e.weight)
        candidates.extend(per_later[:3])

    candidates.sort(key=lambda e: -e.weight)
    return candidates[:MAX_MACRO_EDGES]


def build_outline_graph(
    outline_json: str | None,
    chunks: Sequence[GraphChunk],
    graph: ExtractedGraph,
) -> OutlineGraph:
    entries = _select_bounded_entries(parse_outline_entries(outline_json))
    if not entries or not chunks:
        return OutlineGraph(nodes=[], edges=[])

    max_page = max((c.page_number or 1) for c in chunks)
    ranges = _compute_page_ranges(entries, max_page)
    nodes: list[StructuralNode] = []
    for idx, (entry, (start_p, end_p)) in enumerate(zip(entries, ranges, strict=True)):
        rep = _find_representative_chunk(chunks, start_p, end_p)
        if rep is None:
            continue
        canon = " ".join(tokenize(entry.title))[:180].strip() or f"section_{idx}"
        nodes.append(
            StructuralNode(
                key=f"struct:{idx}:{canon}",
                name=entry.title,
                canonical_name=canon,
                entity_type=_entity_type_for_level(entry.level),
                level=entry.level,
                start_page=start_p,
                end_page=end_p,
                chunk_id=rep.chunk_id,
            )
        )

    hierarchy_edges = _build_hierarchy_edges(nodes)
    macro_edges = _build_macro_links(nodes, chunks, graph)
    combined_edges = (macro_edges + hierarchy_edges)[:MAX_STRUCTURAL_EDGES]
    return OutlineGraph(nodes=nodes, edges=combined_edges)
