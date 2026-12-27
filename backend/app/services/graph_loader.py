import json
import logging
from dataclasses import dataclass

from sqlalchemy import bindparam, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import GraphEdge, GraphEntity

logger = logging.getLogger(__name__)

MAX_EDGES_PER_HOP = 400
_IN_BATCH_SIZE = 400


@dataclass(frozen=True)
class EntityRef:
    id: str
    name: str
    canonical: str
    attachment_id: str
    chunk_ids: tuple[str, ...]
    mention_count: int
    entity_type: str = "entity"


@dataclass(frozen=True)
class EdgeRef:
    id: str
    source_id: str
    target_id: str
    relation: str
    weight: float
    attachment_id: str
    chunk_id: str
    page: int | None
    excerpt: str

    def other(self, node_id: str) -> str:
        return self.target_id if node_id == self.source_id else self.source_id


def _parse_chunk_ids(raw: str) -> tuple[str, ...]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("Failed to decode graph entity chunk_ids_json")
        return ()
    return tuple(str(item) for item in parsed) if isinstance(parsed, list) else ()


async def load_entities(
    db: AsyncSession,
    client_id: str,
    attachment_ids: list[str],
) -> dict[str, EntityRef]:
    if not attachment_ids:
        return {}
    stmt = select(GraphEntity).where(
        GraphEntity.client_id == client_id,
        GraphEntity.attachment_id.in_(attachment_ids),
    )
    rows = (await db.execute(stmt)).scalars().all()
    return {
        row.id: EntityRef(
            id=row.id,
            name=row.name,
            canonical=row.canonical_name,
            attachment_id=row.attachment_id,
            chunk_ids=_parse_chunk_ids(row.chunk_ids_json),
            mention_count=row.mention_count,
            entity_type=row.entity_type,
        )
        for row in rows
    }


async def _load_edges_touching(
    db: AsyncSession,
    client_id: str,
    attachment_ids: list[str],
    node_ids: list[str],
) -> list[EdgeRef]:
    found: dict[str, EdgeRef] = {}
    for start in range(0, len(node_ids), _IN_BATCH_SIZE):
        batch = node_ids[start : start + _IN_BATCH_SIZE]
        stmt = (
            select(GraphEdge)
            .where(
                GraphEdge.client_id == client_id,
                GraphEdge.attachment_id.in_(attachment_ids),
                GraphEdge.source_entity_id.in_(bindparam("nodes", batch, expanding=True))
                | GraphEdge.target_entity_id.in_(bindparam("nodes", batch, expanding=True)),
            )
            .order_by(GraphEdge.weight.desc(), GraphEdge.id)
            .limit(MAX_EDGES_PER_HOP)
        )
        for row in (await db.execute(stmt)).scalars():
            found[row.id] = EdgeRef(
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
    return list(found.values())


async def load_two_hop_edges(
    db: AsyncSession,
    client_id: str,
    attachment_ids: list[str],
    seed_ids: list[str],
) -> list[EdgeRef]:
    first_hop = await _load_edges_touching(db, client_id, attachment_ids, seed_ids)
    seed_set = set(seed_ids)
    neighbors = sorted({edge.other(n) for edge in first_hop for n in seed_set if n in (
        edge.source_id, edge.target_id)} - seed_set)  # fmt: skip
    second_hop = await _load_edges_touching(db, client_id, attachment_ids, neighbors)
    merged = {edge.id: edge for edge in [*first_hop, *second_hop]}
    return list(merged.values())
