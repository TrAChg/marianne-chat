import asyncio
import json
from collections.abc import Sequence
from typing import Any

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.db.models import Attachment, GraphEdge, GraphEntity, new_uuid
from app.services.graph_extractor import ExtractedGraph, GraphChunk, extract_graph

SUMMARY_TOP_N = 20
_INSERT_BATCH_SIZE = 200


async def delete_graph_for_attachment(db: AsyncSession, attachment_id: str) -> None:
    await db.execute(delete(GraphEdge).where(GraphEdge.attachment_id == attachment_id))
    await db.execute(delete(GraphEntity).where(GraphEntity.attachment_id == attachment_id))


def _entity_rows(
    attachment: Attachment,
    graph: ExtractedGraph,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    rows: list[dict[str, Any]] = []
    id_by_canonical: dict[str, str] = {}
    for entity in graph.entities:
        entity_id = new_uuid()
        id_by_canonical[entity.canonical_name] = entity_id
        rows.append(
            {
                "id": entity_id,
                "client_id": attachment.client_id,
                "attachment_id": attachment.id,
                "conversation_id": attachment.conversation_id,
                "name": entity.name[:200],
                "canonical_name": entity.canonical_name[:200],
                "entity_type": entity.entity_type,
                "chunk_ids_json": json.dumps(list(entity.chunk_ids)),
                "mention_count": entity.mention_count,
            }
        )
    return rows, id_by_canonical


def _edge_rows(
    attachment: Attachment,
    graph: ExtractedGraph,
    id_by_canonical: dict[str, str],
) -> list[dict[str, Any]]:
    return [
        {
            "id": new_uuid(),
            "client_id": attachment.client_id,
            "attachment_id": attachment.id,
            "conversation_id": attachment.conversation_id,
            "source_entity_id": id_by_canonical[edge.source],
            "target_entity_id": id_by_canonical[edge.target],
            "relation": edge.relation,
            "weight": edge.weight,
            "evidence_chunk_id": edge.chunk_id,
            "evidence_page": edge.page_number,
            "evidence_excerpt": edge.excerpt,
        }
        for edge in graph.edges
        if edge.source in id_by_canonical and edge.target in id_by_canonical
    ]


async def _bulk_insert(db: AsyncSession, model: Any, rows: list[dict[str, Any]]) -> None:
    for start in range(0, len(rows), _INSERT_BATCH_SIZE):
        await db.execute(insert(model), rows[start : start + _INSERT_BATCH_SIZE])


async def index_attachment_graph(
    db: AsyncSession,
    attachment: Attachment,
    chunks: Sequence[GraphChunk],
) -> tuple[int, int]:
    await delete_graph_for_attachment(db, attachment.id)
    graph = await asyncio.to_thread(extract_graph, chunks)
    entity_rows, id_by_canonical = _entity_rows(attachment, graph)
    edge_rows = _edge_rows(attachment, graph, id_by_canonical)
    await _bulk_insert(db, GraphEntity, entity_rows)
    await _bulk_insert(db, GraphEdge, edge_rows)
    return len(entity_rows), len(edge_rows)


async def link_graph_to_conversation(
    db: AsyncSession,
    client_id: str,
    conversation_id: str,
    attachment_ids: list[str],
) -> None:
    if not attachment_ids:
        return
    chat_attachment_ids = select(Attachment.id).where(
        Attachment.id.in_(attachment_ids),
        Attachment.client_id == client_id,
        Attachment.is_knowledge_base.is_(False),
    )
    for model in (GraphEntity, GraphEdge):
        await db.execute(
            update(model)
            .where(model.attachment_id.in_(chat_attachment_ids), model.client_id == client_id)
            .values(conversation_id=conversation_id)
        )


async def _count(db: AsyncSession, model: Any, client_id: str, attachment_id: str) -> int:
    stmt = select(func.count()).where(
        model.client_id == client_id, model.attachment_id == attachment_id
    )
    return int((await db.execute(stmt)).scalar_one())


async def get_graph_summary(
    db: AsyncSession,
    client_id: str,
    attachment: Attachment,
) -> dict[str, Any]:
    entity_count = await _count(db, GraphEntity, client_id, attachment.id)
    edge_count = await _count(db, GraphEdge, client_id, attachment.id)
    source = aliased(GraphEntity)
    target = aliased(GraphEntity)
    edge_stmt = (
        select(GraphEdge, source.name, target.name)
        .join(source, GraphEdge.source_entity_id == source.id)
        .join(target, GraphEdge.target_entity_id == target.id)
        .where(GraphEdge.client_id == client_id, GraphEdge.attachment_id == attachment.id)
        .order_by(GraphEdge.weight.desc(), GraphEdge.id)
    )
    edge_rows = (await db.execute(edge_stmt.limit(SUMMARY_TOP_N))).all()
    entity_stmt = (
        select(GraphEntity)
        .where(GraphEntity.client_id == client_id, GraphEntity.attachment_id == attachment.id)
        .order_by(GraphEntity.mention_count.desc(), GraphEntity.canonical_name)
        .limit(SUMMARY_TOP_N)
    )
    top_entities = (await db.execute(entity_stmt)).scalars().all()
    return {
        "attachment_id": attachment.id,
        "filename": attachment.filename,
        "entity_count": entity_count,
        "edge_count": edge_count,
        "top_entities": [
            {"name": e.name, "entity_type": e.entity_type, "mention_count": e.mention_count}
            for e in top_entities
        ],
        "top_edges": [
            {
                "source": src,
                "relation": edge.relation,
                "target": tgt,
                "weight": edge.weight,
                "page_number": edge.evidence_page,
            }
            for edge, src, tgt in edge_rows
        ],
    }


__all__ = [
    "delete_graph_for_attachment",
    "get_graph_summary",
    "index_attachment_graph",
    "link_graph_to_conversation",
]
