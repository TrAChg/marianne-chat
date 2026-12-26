import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

from sqlalchemy import bindparam, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import GraphEdge, GraphEntity
from app.services.graph_candidates import tokenize
from app.services.graph_paths import GraphPath
from app.services.rag_context import STOPWORDS

logger = logging.getLogger(__name__)

MAX_SEEDS = 6
MAX_EDGES_PER_HOP = 400
BRIDGE_ONE_HOP_BASE = 1000.0
BRIDGE_TWO_HOP_BASE = 1100.0
CROSS_PAGE_BONUS = 50.0
_IN_BATCH_SIZE = 400
_MIN_PREFIX_CHARS = 4


@dataclass(frozen=True)
class EntityRef:
    id: str
    name: str
    canonical: str
    attachment_id: str
    chunk_ids: tuple[str, ...]
    mention_count: int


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


@dataclass(frozen=True)
class _Candidate:
    priority: float
    edges: tuple[EdgeRef, ...]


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
        )
        for row in rows
    }


def _match_score(entity: EntityRef, query_tokens: list[str], query_text: str) -> float:
    entity_tokens = entity.canonical.split()
    if f" {entity.canonical} " in query_text:
        return 3.0 + min(len(entity_tokens), 4) * 0.1
    content_tokens = [tok for tok in entity_tokens if tok not in STOPWORDS]
    if not content_tokens:
        return 0.0
    if len(content_tokens) >= 2:
        overlap = sum(1 for tok in content_tokens if tok in query_tokens)
        return 2.0 * overlap / len(content_tokens) if overlap >= 2 else 0.0
    token = content_tokens[0]
    for q_tok in query_tokens:
        shorter = min(len(q_tok), len(token))
        if shorter >= _MIN_PREFIX_CHARS and (q_tok.startswith(token) or token.startswith(q_tok)):
            return 1.5
    return 0.0


def _select_diverse_seeds(scored: list[tuple[float, EntityRef]]) -> list[EntityRef]:
    by_canonical: dict[str, list[EntityRef]] = defaultdict(list)
    for _, entity in scored:
        by_canonical[entity.canonical].append(entity)
    seeds: list[EntityRef] = []
    groups = list(by_canonical.values())
    depth = 0
    while len(seeds) < MAX_SEEDS:
        added = False
        for group in groups:
            if depth < len(group):
                seeds.append(group[depth])
                added = True
                if len(seeds) >= MAX_SEEDS:
                    break
        if not added:
            break
        depth += 1
    return seeds


def find_seed_entities(
    query: str,
    entities: dict[str, EntityRef],
    anchor_chunk_ids: list[str],
) -> list[EntityRef]:
    query_tokens = [tok for tok in tokenize(query) if tok not in STOPWORDS]
    query_text = f" {' '.join(tokenize(query))} "
    scored = [
        (score, entity)
        for entity in entities.values()
        if (score := _match_score(entity, query_tokens, query_text)) >= 1.5
    ]
    scored.sort(key=lambda item: (-item[0], -item[1].mention_count, item[1].canonical, item[1].id))
    seeds = _select_diverse_seeds(scored)
    seen_canonicals = {seed.canonical for seed in seeds}
    if len(seen_canonicals) <= 1:
        seeds.extend(_anchor_entities(entities, anchor_chunk_ids, seen_canonicals))
    return seeds


def _anchor_entities(
    entities: dict[str, EntityRef],
    anchor_chunk_ids: list[str],
    exclude_canonicals: set[str],
    limit: int = 2,
) -> list[EntityRef]:
    anchors = set(anchor_chunk_ids[:2])
    pool = [
        entity
        for entity in entities.values()
        if entity.canonical not in exclude_canonicals and anchors.intersection(entity.chunk_ids)
    ]
    pool.sort(key=lambda e: (-e.mention_count, e.canonical, e.id))
    chosen: list[EntityRef] = []
    seen: set[str] = set()
    for entity in pool:
        if entity.canonical in seen:
            continue
        seen.add(entity.canonical)
        chosen.append(entity)
        if len(chosen) >= limit:
            break
    return chosen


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


def _adjacency(edges: list[EdgeRef]) -> dict[str, list[EdgeRef]]:
    adjacency: dict[str, list[EdgeRef]] = defaultdict(list)
    for edge in edges:
        adjacency[edge.source_id].append(edge)
        adjacency[edge.target_id].append(edge)
    for neighbors in adjacency.values():
        neighbors.sort(key=lambda e: (-e.weight, e.id))
    return adjacency


def _best_between(adjacency: dict[str, list[EdgeRef]], a: str, b: str) -> EdgeRef | None:
    return next((e for e in adjacency.get(a, []) if e.other(a) == b), None)


def _pages_differ(edges: tuple[EdgeRef, ...]) -> bool:
    pages = {edge.page for edge in edges if edge.page is not None}
    return len(pages) > 1


def _bridge_candidates(
    seed_ids: list[str], adjacency: dict[str, list[EdgeRef]]
) -> list[_Candidate]:
    candidates: list[_Candidate] = []
    for a, b in combinations(dict.fromkeys(seed_ids), 2):
        direct = _best_between(adjacency, a, b)
        if direct is not None:
            candidates.append(_Candidate(BRIDGE_ONE_HOP_BASE + direct.weight, (direct,)))
        best: tuple[float, tuple[EdgeRef, ...]] | None = None
        for first in adjacency.get(a, []):
            mid = first.other(a)
            if mid in (a, b):
                continue
            second = _best_between(adjacency, mid, b)
            if second is None or second.id == first.id:
                continue
            total = first.weight + second.weight
            if best is None or total > best[0]:
                best = (total, (first, second))
        if best is not None:
            bonus = CROSS_PAGE_BONUS if _pages_differ(best[1]) else 0.0
            candidates.append(_Candidate(BRIDGE_TWO_HOP_BASE + best[0] + bonus, best[1]))
    return candidates


def _expansion_candidates(
    seed_ids: list[str],
    adjacency: dict[str, list[EdgeRef]],
    per_seed: int = 2,
) -> list[_Candidate]:
    seed_set = set(seed_ids)
    candidates: list[_Candidate] = []
    for seed in dict.fromkeys(seed_ids):
        taken = 0
        for edge in adjacency.get(seed, []):
            neighbor = edge.other(seed)
            if neighbor in seed_set:
                continue
            onward = next(
                (
                    e
                    for e in adjacency.get(neighbor, [])
                    if e.id != edge.id and e.other(neighbor) not in seed_set
                ),
                None,
            )
            candidates.append(_Candidate(edge.weight, (edge,)))
            if onward is not None:
                candidates.append(_Candidate(onward.weight * 0.5, (edge, onward)))
            taken += 1
            if taken >= per_seed:
                break
    return candidates


def find_graph_paths(
    seed_ids: list[str],
    edges: list[EdgeRef],
    entities: dict[str, EntityRef],
    filenames: dict[str, str],
    max_paths: int,
) -> list[GraphPath]:
    adjacency = _adjacency(edges)
    candidates = _bridge_candidates(seed_ids, adjacency) + _expansion_candidates(
        seed_ids, adjacency
    )
    candidates.sort(key=lambda c: (-c.priority, tuple(e.id for e in c.edges)))
    chosen: dict[str, GraphPath] = {}
    for candidate in candidates:
        fresh = [edge for edge in candidate.edges if edge.id not in chosen]
        if not fresh or len(chosen) + len(fresh) > max_paths:
            continue
        for hop, edge in enumerate(candidate.edges, start=1):
            if edge.id in chosen:
                continue
            chosen[edge.id] = _to_graph_path(edge, hop, entities, filenames)
    return list(chosen.values())


def _to_graph_path(
    edge: EdgeRef,
    hop: int,
    entities: dict[str, EntityRef],
    filenames: dict[str, str],
) -> GraphPath:
    return GraphPath(
        source_entity=entities[edge.source_id].name,
        relation=edge.relation,
        target_entity=entities[edge.target_id].name,
        hop=hop,
        weight=edge.weight,
        attachment_id=edge.attachment_id,
        filename=filenames.get(edge.attachment_id, ""),
        evidence_chunk_id=edge.chunk_id,
        evidence_page=edge.page,
        evidence_excerpt=edge.excerpt,
    )
