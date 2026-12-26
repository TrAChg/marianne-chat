from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

from app.services.graph_candidates import tokenize
from app.services.graph_loader import (
    MAX_EDGES_PER_HOP,
    EdgeRef,
    EntityRef,
    load_entities,
    load_two_hop_edges,
)
from app.services.graph_paths import GraphPath
from app.services.rag_context import STOPWORDS

MAX_SEEDS = 8
MAX_PATHS = 16
BRIDGE_ONE_HOP_BASE = 1000.0
BRIDGE_TWO_HOP_BASE = 1100.0
CROSS_PAGE_BONUS = 50.0
SEMANTIC_RELATION_BONUS = 25.0
CONNECTED_SUBGRAPH_BONUS = 15.0
TYPED_SEMANTIC_RELATIONS: frozenset[str] = frozenset(
    {
        "uses",
        "defines",
        "depends_on",
        "extends",
        "contrasts_with",
        "implements",
        "part_of",
        "computes",
    }
)
_MIN_PREFIX_CHARS = 4

__all__ = [
    "BRIDGE_ONE_HOP_BASE",
    "BRIDGE_TWO_HOP_BASE",
    "CONNECTED_SUBGRAPH_BONUS",
    "CROSS_PAGE_BONUS",
    "MAX_EDGES_PER_HOP",
    "MAX_PATHS",
    "MAX_SEEDS",
    "SEMANTIC_RELATION_BONUS",
    "TYPED_SEMANTIC_RELATIONS",
    "EdgeRef",
    "EntityRef",
    "find_graph_paths",
    "find_seed_entities",
    "load_entities",
    "load_two_hop_edges",
]


@dataclass(frozen=True)
class _Candidate:
    priority: float
    edges: tuple[EdgeRef, ...]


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


def _edge_score(edge: EdgeRef) -> float:
    bonus = SEMANTIC_RELATION_BONUS if edge.relation in TYPED_SEMANTIC_RELATIONS else 0.0
    return edge.weight + bonus


def _adjacency(edges: list[EdgeRef]) -> dict[str, list[EdgeRef]]:
    adjacency: dict[str, list[EdgeRef]] = defaultdict(list)
    for edge in edges:
        adjacency[edge.source_id].append(edge)
        adjacency[edge.target_id].append(edge)
    for neighbors in adjacency.values():
        neighbors.sort(key=lambda e: (-_edge_score(e), -e.weight, e.id))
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
            candidates.append(_Candidate(BRIDGE_ONE_HOP_BASE + _edge_score(direct), (direct,)))
        best: tuple[float, tuple[EdgeRef, ...]] | None = None
        for first in adjacency.get(a, []):
            mid = first.other(a)
            if mid in (a, b):
                continue
            second = _best_between(adjacency, mid, b)
            if second is None or second.id == first.id:
                continue
            total = _edge_score(first) + _edge_score(second)
            if best is None or total > best[0]:
                best = (total, (first, second))
        if best is not None:
            bonus = CROSS_PAGE_BONUS if _pages_differ(best[1]) else 0.0
            candidates.append(_Candidate(BRIDGE_TWO_HOP_BASE + best[0] + bonus, best[1]))
    return candidates


def _expansion_candidates(
    seed_ids: list[str],
    adjacency: dict[str, list[EdgeRef]],
    per_seed: int = 4,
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
            candidates.append(_Candidate(_edge_score(edge), (edge,)))
            if onward is not None:
                chain_score = _edge_score(edge) + _edge_score(onward) * 0.6
                if len(adjacency.get(neighbor, [])) >= 2:
                    chain_score += CONNECTED_SUBGRAPH_BONUS
                candidates.append(_Candidate(chain_score, (edge, onward)))
            taken += 1
            if taken >= per_seed:
                break
    return candidates


def find_graph_paths(
    seed_ids: list[str],
    edges: list[EdgeRef],
    entities: dict[str, EntityRef],
    filenames: dict[str, str],
    max_paths: int = MAX_PATHS,
) -> list[GraphPath]:
    adjacency = _adjacency(edges)
    per_seed = min(8, max(6, (max_paths + 1) // max(len(seed_ids), 1)))
    remaining = _bridge_candidates(seed_ids, adjacency) + _expansion_candidates(
        seed_ids, adjacency, per_seed=per_seed
    )
    chosen: dict[str, GraphPath] = {}
    chosen_nodes: set[str] = set()
    while remaining and len(chosen) < max_paths:
        best_idx = -1
        best_key: tuple[float, tuple[str, ...]] | None = None
        for idx, candidate in enumerate(remaining):
            fresh = [edge for edge in candidate.edges if edge.id not in chosen]
            if not fresh or len(chosen) + len(fresh) > max_paths:
                continue
            nodes = {n for e in candidate.edges for n in (e.source_id, e.target_id)}
            conn_bonus = CONNECTED_SUBGRAPH_BONUS if nodes & chosen_nodes else 0.0
            key = (-(candidate.priority + conn_bonus), tuple(e.id for e in candidate.edges))
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx
        if best_idx < 0:
            break
        picked = remaining.pop(best_idx)
        for hop, edge in enumerate(picked.edges, start=1):
            if edge.id in chosen:
                continue
            chosen[edge.id] = _to_graph_path(edge, hop, entities, filenames)
            chosen_nodes.update((edge.source_id, edge.target_id))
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
