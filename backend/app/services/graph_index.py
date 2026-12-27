import asyncio
import json
from collections.abc import Sequence
from typing import Any

from sqlalchemy import delete, insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Attachment, GraphEdge, GraphEntity, new_uuid
from app.services.graph_extractor import ExtractedGraph, GraphChunk, extract_graph
from app.services.graph_outline import OutlineGraph, build_outline_graph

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


def _outline_rows(
    attachment: Attachment,
    outline_graph: OutlineGraph,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    entity_rows: list[dict[str, Any]] = []
    id_by_key: dict[str, str] = {}
    for node in outline_graph.nodes:
        entity_id = new_uuid()
        id_by_key[node.key] = entity_id
        entity_rows.append(
            {
                "id": entity_id,
                "client_id": attachment.client_id,
                "attachment_id": attachment.id,
                "conversation_id": attachment.conversation_id,
                "name": node.name[:200],
                "canonical_name": node.canonical_name[:200],
                "entity_type": node.entity_type,
                "chunk_ids_json": json.dumps([node.chunk_id]),
                "mention_count": 1,
            }
        )
    edge_rows = [
        {
            "id": new_uuid(),
            "client_id": attachment.client_id,
            "attachment_id": attachment.id,
            "conversation_id": attachment.conversation_id,
            "source_entity_id": id_by_key[edge.source_key],
            "target_entity_id": id_by_key[edge.target_key],
            "relation": edge.relation,
            "weight": edge.weight,
            "evidence_chunk_id": edge.chunk_id,
            "evidence_page": edge.page_number,
            "evidence_excerpt": edge.excerpt,
        }
        for edge in outline_graph.edges
        if edge.source_key in id_by_key and edge.target_key in id_by_key
    ]
    return entity_rows, edge_rows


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
    outline_graph = await asyncio.to_thread(
        build_outline_graph, attachment.outline_json, chunks, graph
    )
    entity_rows, id_by_canonical = _entity_rows(attachment, graph)
    edge_rows = _edge_rows(attachment, graph, id_by_canonical)
    struct_entities, struct_edges = _outline_rows(attachment, outline_graph)
    all_entities = [*entity_rows, *struct_entities]
    all_edges = [*edge_rows, *struct_edges]
    await _bulk_insert(db, GraphEntity, all_entities)
    await _bulk_insert(db, GraphEdge, all_edges)
    return len(all_entities), len(all_edges)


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


__all__ = [
    "delete_graph_for_attachment",
    "index_attachment_graph",
    "link_graph_to_conversation",
]
