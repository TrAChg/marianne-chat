from dataclasses import dataclass, replace

from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Attachment, DocumentChunk
from app.services.graph_index import (
    delete_graph_for_attachment,
    index_attachment_graph,
    link_graph_to_conversation,
)
from app.services.graph_paths import GraphPath
from app.services.graph_traversal import (
    find_graph_paths,
    find_seed_entities,
    load_entities,
    load_two_hop_edges,
)
from app.services.rag_context import (
    RetrievedSource,
    compute_source_context_budget,
    enforce_context_budget,
    make_excerpt,
    sort_sources_reading_order,
)
from app.services.rag_embeddings import EmbeddingService
from app.services.rag_store import expand_neighbor_chunks, retrieve_hybrid

DEFAULT_MAX_BRIDGE_CHUNKS = 5
DEFAULT_MAX_GRAPH_PATHS = 16


async def _load_scoped_attachments(
    db: AsyncSession,
    client_id: str,
    conversation_id: str | None,
) -> dict[str, str]:
    stmt = select(Attachment.id, Attachment.filename).where(Attachment.client_id == client_id)
    if conversation_id:
        stmt = stmt.where(
            or_(
                Attachment.is_knowledge_base.is_(True),
                and_(
                    Attachment.conversation_id == conversation_id,
                    Attachment.message_id.is_not(None),
                ),
            )
        )
    else:
        stmt = stmt.where(Attachment.is_knowledge_base.is_(True))

    rows = (await db.execute(stmt)).all()
    return {str(att_id): str(filename) for att_id, filename in rows}


async def _fetch_bridge_sources(
    db: AsyncSession,
    client_id: str,
    graph_paths: list[GraphPath],
    existing_chunk_ids: set[str],
    filenames: dict[str, str],
    max_bridge_chunks: int,
) -> list[RetrievedSource]:
    if max_bridge_chunks <= 0:
        return []

    ordered_ids: list[str] = []
    weight_by_chunk: dict[str, float] = {}
    for path in graph_paths:
        cid = path.evidence_chunk_id
        if cid in existing_chunk_ids or cid in weight_by_chunk:
            continue
        ordered_ids.append(cid)
        weight_by_chunk[cid] = path.weight
        if len(ordered_ids) >= max_bridge_chunks:
            break

    if not ordered_ids:
        return []

    stmt = select(DocumentChunk).where(
        DocumentChunk.client_id == client_id,
        DocumentChunk.id.in_(ordered_ids),
    )
    chunks_by_id = {chunk.id: chunk for chunk in (await db.execute(stmt)).scalars()}

    bridge_sources: list[RetrievedSource] = []
    for cid in ordered_ids:
        chunk = chunks_by_id.get(cid)
        if chunk is None:
            continue
        bridge_sources.append(
            RetrievedSource(
                index=0,
                chunk_id=chunk.id,
                attachment_id=chunk.attachment_id,
                filename=filenames.get(chunk.attachment_id, ""),
                page_number=chunk.page_number,
                excerpt=make_excerpt(chunk.content),
                score=round(weight_by_chunk[cid], 6),
                retrieval_mode="graph_bridge",
                content=chunk.content,
                chunk_index=chunk.chunk_index,
            )
        )
    return bridge_sources


def _reindex_sources(sources: list[RetrievedSource]) -> list[RetrievedSource]:
    return [replace(source, index=idx) for idx, source in enumerate(sources, start=1)]


@dataclass(frozen=True)
class _FinalizeGraphRequest:
    client_id: str
    baseline_sources: list[RetrievedSource]
    bridge_sources: list[RetrievedSource]
    graph_paths: list[GraphPath]
    query: str
    expand_neighbors: bool


async def _finalize_graph_sources(
    db: AsyncSession,
    req: _FinalizeGraphRequest,
) -> list[RetrievedSource]:
    seen_ids = {source.chunk_id for source in req.baseline_sources}
    prioritized = [
        *req.baseline_sources,
        *(source for source in req.bridge_sources if source.chunk_id not in seen_ids),
    ]
    source_budget = compute_source_context_budget(req.graph_paths)
    if req.expand_neighbors:
        return await expand_neighbor_chunks(
            db,
            req.client_id,
            prioritized,
            query=req.query,
            max_context_chars=source_budget,
        )
    budgeted = enforce_context_budget(prioritized, max_context_chars=source_budget)
    return _reindex_sources(sort_sources_reading_order(budgeted))


async def retrieve_graph_rag(
    db: AsyncSession,
    embedding_service: EmbeddingService,
    *,
    client_id: str,
    conversation_id: str | None,
    query: str,
    top_k: int = 8,
    max_bridge_chunks: int = DEFAULT_MAX_BRIDGE_CHUNKS,
    max_paths: int = DEFAULT_MAX_GRAPH_PATHS,
    expand_neighbors: bool = False,
) -> tuple[list[RetrievedSource], list[GraphPath]]:
    if not query.strip() or top_k <= 0:
        return [], []

    baseline_sources = await retrieve_hybrid(
        db,
        embedding_service,
        client_id=client_id,
        conversation_id=conversation_id or "",
        query=query,
        top_k=top_k,
        expand_neighbors=False,
    )
    filenames = await _load_scoped_attachments(db, client_id, conversation_id)
    allowed_ids = list(filenames)
    entities = await load_entities(db, client_id, allowed_ids) if allowed_ids else {}
    seeds = (
        find_seed_entities(query, entities, [s.chunk_id for s in baseline_sources])
        if entities
        else []
    )
    seed_ids = [seed.id for seed in seeds]
    edges = await load_two_hop_edges(db, client_id, allowed_ids, seed_ids) if seed_ids else []
    graph_paths = (
        find_graph_paths(seed_ids, edges, entities, filenames, max_paths=max_paths) if edges else []
    )
    bridge_sources = (
        await _fetch_bridge_sources(
            db,
            client_id,
            graph_paths,
            {source.chunk_id for source in baseline_sources},
            filenames,
            max_bridge_chunks,
        )
        if graph_paths
        else []
    )
    merged = await _finalize_graph_sources(
        db,
        _FinalizeGraphRequest(
            client_id=client_id,
            baseline_sources=baseline_sources,
            bridge_sources=bridge_sources,
            graph_paths=graph_paths,
            query=query,
            expand_neighbors=expand_neighbors,
        ),
    )
    return merged, graph_paths


__all__ = [
    "GraphPath",
    "delete_graph_for_attachment",
    "index_attachment_graph",
    "link_graph_to_conversation",
    "retrieve_graph_rag",
]
