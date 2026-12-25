from dataclasses import replace

from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Attachment, DocumentChunk
from app.services.graph_index import (
    delete_graph_for_attachment,
    get_graph_summary,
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
from app.services.rag_context import RetrievedSource, make_excerpt
from app.services.rag_embeddings import EmbeddingService
from app.services.rag_store import retrieve_hybrid

DEFAULT_MAX_BRIDGE_CHUNKS = 3
DEFAULT_MAX_GRAPH_PATHS = 8


async def _load_scoped_attachments(
    db: AsyncSession,
    client_id: str,
    conversation_id: str | None,
    attachment_ids: list[str] | None,
) -> dict[str, str]:
    stmt = select(Attachment.id, Attachment.filename).where(Attachment.client_id == client_id)
    if attachment_ids is not None:
        if not attachment_ids:
            return {}
        stmt = stmt.where(Attachment.id.in_(attachment_ids))
    elif conversation_id:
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
            )
        )
    return bridge_sources


def _reindex_sources(sources: list[RetrievedSource]) -> list[RetrievedSource]:
    return [replace(source, index=idx) for idx, source in enumerate(sources, start=1)]


async def retrieve_graph_rag(
    db: AsyncSession,
    embedding_service: EmbeddingService,
    *,
    client_id: str,
    conversation_id: str | None,
    query: str,
    attachment_ids: list[str] | None = None,
    top_k: int = 6,
    max_bridge_chunks: int = DEFAULT_MAX_BRIDGE_CHUNKS,
    max_paths: int = DEFAULT_MAX_GRAPH_PATHS,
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
    )

    filenames = await _load_scoped_attachments(db, client_id, conversation_id, attachment_ids)
    allowed_ids = list(filenames)
    if not allowed_ids:
        return baseline_sources, []

    entities = await load_entities(db, client_id, allowed_ids)
    if not entities:
        return baseline_sources, []

    anchor_chunk_ids = [source.chunk_id for source in baseline_sources]
    seeds = find_seed_entities(query, entities, anchor_chunk_ids)
    if not seeds:
        return baseline_sources, []

    seed_ids = [seed.id for seed in seeds]
    edges = await load_two_hop_edges(db, client_id, allowed_ids, seed_ids)
    if not edges:
        return baseline_sources, []

    graph_paths = find_graph_paths(seed_ids, edges, entities, filenames, max_paths=max_paths)
    if not graph_paths:
        return baseline_sources, []

    existing_chunk_ids = {source.chunk_id for source in baseline_sources}
    bridge_sources = await _fetch_bridge_sources(
        db,
        client_id,
        graph_paths,
        existing_chunk_ids,
        filenames,
        max_bridge_chunks,
    )
    merged = _reindex_sources([*baseline_sources, *bridge_sources])
    return merged, graph_paths


__all__ = [
    "GraphPath",
    "delete_graph_for_attachment",
    "get_graph_summary",
    "index_attachment_graph",
    "link_graph_to_conversation",
    "retrieve_graph_rag",
]
