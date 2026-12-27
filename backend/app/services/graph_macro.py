from collections import defaultdict
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import GraphEdge
from app.services.graph_loader import EdgeRef, EntityRef
from app.services.graph_paths import GraphPath
from app.services.rag_context import RetrievedSource

MACRO_RELATIONS: tuple[str, ...] = ("builds_on", "connects_to", "contains")


def edge_to_graph_path(
    edge: EdgeRef,
    entities: dict[str, EntityRef],
    filenames: dict[str, str],
) -> GraphPath | None:
    src = entities.get(edge.source_id)
    tgt = entities.get(edge.target_id)
    if src is None or tgt is None:
        return None
    return GraphPath(
        source_entity=src.name,
        relation=edge.relation,
        target_entity=tgt.name,
        hop=1,
        weight=edge.weight,
        attachment_id=edge.attachment_id,
        filename=filenames.get(edge.attachment_id, ""),
        evidence_chunk_id=edge.chunk_id,
        evidence_page=edge.page,
        evidence_excerpt=edge.excerpt,
    )


async def load_relation_edges(
    db: AsyncSession,
    client_id: str,
    attachment_ids: list[str],
    relations: tuple[str, ...],
    limit: int | None = 200,
    *,
    max_page: int | None = None,
) -> list[EdgeRef]:
    if not attachment_ids:
        return []
    stmt = select(GraphEdge).where(
        GraphEdge.client_id == client_id,
        GraphEdge.attachment_id.in_(attachment_ids),
        GraphEdge.relation.in_(relations),
    )
    if max_page is not None:
        stmt = stmt.where(
            GraphEdge.evidence_page.is_not(None),
            GraphEdge.evidence_page <= max_page,
        )
    stmt = stmt.order_by(
        GraphEdge.weight.desc(),
        func.coalesce(GraphEdge.evidence_page, 0).asc(),
        GraphEdge.id.asc(),
    )
    if limit is not None:
        stmt = stmt.limit(limit)
    rows = (await db.execute(stmt)).scalars().all()
    return [
        EdgeRef(
            id=row.id,
            source_id=row.source_entity_id,
            target_id=row.target_entity_id,
            relation=row.relation,
            weight=row.weight,
            attachment_id=row.attachment_id,
            chunk_id=row.evidence_chunk_id,
            page=row.evidence_page,
            excerpt=row.evidence_excerpt,
        )
        for row in rows
    ]


def _round_robin_hierarchy_edges(
    hierarchy_pool: list[EdgeRef],
    max_take: int,
    seen_ids: set[str],
) -> list[EdgeRef]:
    if max_take <= 0 or not hierarchy_pool:
        return []
    by_part: dict[str, list[EdgeRef]] = defaultdict(list)
    for edge in hierarchy_pool:
        by_part[edge.source_id].append(edge)
    for group in by_part.values():
        group.sort(key=lambda e: (e.page or 0, e.excerpt, e.id))

    groups = sorted(
        by_part.values(),
        key=lambda g: (g[0].page or 0, g[0].excerpt, g[0].id),
    )
    picked: list[EdgeRef] = []
    depth = 0
    while len(picked) < max_take and groups:
        added = False
        for group in groups:
            if depth >= len(group):
                continue
            edge = group[depth]
            added = True
            if edge.id not in seen_ids:
                picked.append(edge)
                seen_ids.add(edge.id)
                if len(picked) >= max_take:
                    break
        if not added:
            break
        depth += 1
    return picked


def select_macro_graph_paths(
    edges: list[EdgeRef],
    entities: dict[str, EntityRef],
    filenames: dict[str, str],
    max_paths: int,
) -> list[GraphPath]:
    if max_paths <= 0:
        return []
    macro_edges = sorted(
        (e for e in edges if e.relation in ("builds_on", "connects_to")),
        key=lambda e: (-e.weight, e.page or 0, e.excerpt, e.id),
    )
    contains_edges = [e for e in edges if e.relation == "contains"]
    part_contains = [
        e
        for e in contains_edges
        if (ent := entities.get(e.source_id)) is not None and ent.entity_type == "part"
    ]
    hierarchy_pool = part_contains or contains_edges

    macro_cap = min(max_paths, max(4, max_paths // 2)) if hierarchy_pool else max_paths
    selected_edges = list(macro_edges[:macro_cap])
    seen_ids = {e.id for e in selected_edges}
    selected_edges.extend(
        _round_robin_hierarchy_edges(hierarchy_pool, max_paths - len(selected_edges), seen_ids)
    )

    remaining_contains = sorted(
        contains_edges,
        key=lambda e: (-e.weight, e.page or 0, e.excerpt, e.id),
    )
    for edge in [*macro_edges, *remaining_contains]:
        if len(selected_edges) >= max_paths:
            break
        if edge.id not in seen_ids:
            selected_edges.append(edge)
            seen_ids.add(edge.id)

    paths = [edge_to_graph_path(e, entities, filenames) for e in selected_edges]
    return [p for p in paths if p is not None][:max_paths]


@dataclass(frozen=True)
class ParentPathContext:
    client_id: str
    entities: dict[str, EntityRef]
    filenames: dict[str, str]
    baseline_sources: list[RetrievedSource]
    graph_paths: list[GraphPath]
    max_paths: int


def _edge_recency_key(
    edge: EdgeRef,
    entities: dict[str, EntityRef],
) -> tuple[int, float, str, str]:
    tgt = entities.get(edge.target_id)
    return (edge.page or 0, edge.weight, tgt.name if tgt is not None else "", edge.id)


def _select_containing_edges(
    candidates: list[EdgeRef],
    entities: dict[str, EntityRef],
) -> list[EdgeRef]:
    valid = [
        e
        for e in candidates
        if e.page is not None and e.source_id in entities and e.target_id in entities
    ]
    if not valid:
        return []

    part_edges = [e for e in valid if entities[e.source_id].entity_type == "part"]
    if not part_edges:
        return [max(valid, key=lambda e: _edge_recency_key(e, entities))]

    best_part_edge = max(part_edges, key=lambda e: _edge_recency_key(e, entities))
    selected = [best_part_edge]
    if entities[best_part_edge.target_id].entity_type == "chapter":
        best_page = best_part_edge.page or 0
        section_edges = [
            e
            for e in valid
            if e.source_id == best_part_edge.target_id
            and entities[e.target_id].entity_type == "section"
            and (e.page or 0) >= best_page
        ]
        if section_edges:
            selected.append(max(section_edges, key=lambda e: _edge_recency_key(e, entities)))
    return selected


async def attach_parent_structural_paths(
    db: AsyncSession,
    ctx: ParentPathContext,
) -> list[GraphPath]:
    if not ctx.baseline_sources or ctx.max_paths <= 0:
        return ctx.graph_paths
    top = ctx.baseline_sources[0]
    if top.page_number is None:
        return ctx.graph_paths
    candidates = await load_relation_edges(
        db,
        ctx.client_id,
        [top.attachment_id],
        ("contains",),
        limit=None,
        max_page=top.page_number,
    )
    selected_edges = _select_containing_edges(candidates, ctx.entities)
    if not selected_edges:
        return ctx.graph_paths

    existing_keys = {(p.source_entity, p.relation, p.target_entity) for p in ctx.graph_paths}
    parent_paths: list[GraphPath] = []
    for edge in selected_edges:
        path = edge_to_graph_path(edge, ctx.entities, ctx.filenames)
        if path is None:
            continue
        key = (path.source_entity, path.relation, path.target_entity)
        if key not in existing_keys:
            parent_paths.append(path)
            existing_keys.add(key)
    parent_paths = parent_paths[: ctx.max_paths]
    if not parent_paths:
        return ctx.graph_paths
    keep_local = max(0, ctx.max_paths - len(parent_paths))
    return [*ctx.graph_paths[:keep_local], *parent_paths]
