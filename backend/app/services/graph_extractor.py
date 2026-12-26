import math
import re
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from app.services.graph_candidates import (
    TOKEN_RE,
    Candidate,
    classify_entity,
    find_candidates,
    fold,
)
from app.services.rag_context import make_excerpt
from app.services.toc_detection import is_toc_like_chunk

MAX_GRAPH_ENTITIES_PER_DOC = 250
MAX_GRAPH_EDGES_PER_DOC = 800
MAX_ENTITIES_PER_CHUNK = 10
GENERIC_DF_RATIO = 0.25
GENERIC_DF_MIN_CHUNKS = 20
MAX_RELATION_GAP_CHARS = 80
CO_OCCURS = "co_occurs_with"
_SAME_SENTENCE_WEIGHT = 1.0
_SAME_CHUNK_WEIGHT = 0.4
_EXPLICIT_WEIGHT = 3.0
_SENTENCE_BREAK_RE = re.compile(r"[.!?;](?:\s|$)|\n{2,}")
_INTRA_PHRASE_SEP_RE = re.compile(
    r"^(?:[ \t]+|[ \t]*[-–—'’/&+]?[ \t]*\r?\n[ \t]*|[ \t]*[-–—'’/&+][ \t]*)$"
)
_END_BOUNDARY = r"(?:\b|(?<=['’]))"

# (pattern on accent-folded gap text, relation, subject/object reversed)
_RELATION_RULES: tuple[tuple[re.Pattern[str], str, bool], ...] = tuple(
    (re.compile(rf"\b(?:{pattern}){_END_BOUNDARY}"), relation, reversed_)
    for pattern, relation, reversed_ in (
        (r"is used by|(?:est|sont) utilisee?s? par", "uses", True),
        (r"is computed by|(?:est|sont) calculee?s? par|is estimated by|(?:est|sont) estimee?s? par"
         r"|deriv(?:es?|ed) from|derive(?:nt)? (?:de|d['’])",
         "computes", True),
        (r"is implemented by|(?:est|sont) implementee?s? par", "implements", True),
        (r"uses?|using|utilis\w+|employs?|emploie\w*|leverages?", "uses", False),
        (r"defines?|defined as|definit|definissent|denotes?|stands for",
         "defines", False),
        (r"depends? on|rel(?:ies|y) on|requires?|depend(?:ent)? (?:de|d['’])|necessite\w*"
         r"|requier(?:t|ent)|repose(?:nt)? sur|s['’\s]appuie(?:nt)? sur", "depends_on", False),
        (r"extends?|generali[sz]es?|etend\w*|extension (?:de|d['’])|builds? on",
         "extends", False),
        (r"contrasts? with|unlike|versus|vs|differs? from|s['’\s]oppose(?:nt)? a|contrairement a"
         r"|differente?s? (?:de|d['’])", "contrasts_with", False),
        (r"implements?|implemente\w*|realise\w*|realizes?", "implements", False),
        (r"is part of|part of|belongs? to|component of|composant (?:de|d['’])"
         r"|fait partie (?:de|d['’])|partie (?:de|d['’])|inclus dans|included in",
         "part_of", False),
        (r"computes?|calculates?|calcule\w*|estimates?|estime\w*|produces?|yields?",
         "computes", False),
    )
)  # fmt: skip


@dataclass(frozen=True)
class GraphChunk:
    chunk_id: str
    page_number: int | None
    content: str


@dataclass(frozen=True)
class ExtractedEntity:
    name: str
    canonical_name: str
    entity_type: str
    chunk_ids: tuple[str, ...]
    mention_count: int


@dataclass(frozen=True)
class ExtractedEdge:
    source: str
    target: str
    relation: str
    weight: float
    chunk_id: str
    page_number: int | None
    excerpt: str


@dataclass(frozen=True)
class ExtractedGraph:
    entities: list[ExtractedEntity] = field(default_factory=list)
    edges: list[ExtractedEdge] = field(default_factory=list)


@dataclass
class _EdgeAcc:
    weight: float = 0.0
    best: float = 0.0
    chunk_id: str = ""
    page: int | None = None
    excerpt: str = ""


@dataclass(frozen=True)
class _Mention:
    start: int
    end: int
    entity: int


def _candidate_chunks(
    candidate: Candidate,
    direct: set[int],
    inverted: dict[str, set[int]],
) -> set[int]:
    if candidate.shape not in {"phrase", "heading"}:
        return direct
    token_sets = sorted((inverted.get(tok, set()) for tok in candidate.canonical.split()), key=len)
    joint = set(token_sets[0]).intersection(*token_sets[1:]) if token_sets else set()
    return joint | direct


def _score_candidate(candidate: Candidate, chunk_idxs: set[int], pages: list[int | None]) -> float:
    df = len(chunk_idxs)
    known_pages = [page for i in chunk_idxs if (page := pages[i]) is not None]
    span = (max(known_pages) - min(known_pages)) if known_pages else 0
    score = math.log2(1 + df) * (1.5 if span >= 5 else 1.0)
    if candidate.shape in {"phrase", "heading", "hyphen", "mixed"}:
        score *= 1.2
    return score


def _select_entities(
    chunks: Sequence[GraphChunk],
    folded_tokens: list[list[str]],
) -> list[tuple[Candidate, bool]]:
    direct: dict[str, set[int]] = defaultdict(set)
    by_canonical: dict[str, Candidate] = {}
    non_heading: set[str] = set()
    for idx, chunk in enumerate(chunks):
        for canonical, candidate in find_candidates(chunk.content).items():
            direct[canonical].add(idx)
            by_canonical.setdefault(canonical, candidate)
            if candidate.shape != "heading":
                non_heading.add(canonical)
    inverted: dict[str, set[int]] = defaultdict(set)
    for idx, tokens in enumerate(folded_tokens):
        for tok in set(tokens):
            inverted[tok].add(idx)

    pages = [chunk.page_number for chunk in chunks]
    scored: list[tuple[float, str]] = []
    for canonical, candidate in by_canonical.items():
        idxs = _candidate_chunks(candidate, direct[canonical], inverted)
        min_df = 2 if candidate.shape in {"phrase", "heading"} else 1
        if len(idxs) < min_df:
            continue
        score = _score_candidate(candidate, idxs, pages)
        if len(chunks) >= GENERIC_DF_MIN_CHUNKS and len(idxs) / len(chunks) > GENERIC_DF_RATIO:
            score *= 0.2
        scored.append((score, canonical))
    scored.sort(key=lambda item: (-item[0], item[1]))
    top = scored[:MAX_GRAPH_ENTITIES_PER_DOC]
    return [(by_canonical[canon], canon in non_heading) for _, canon in top]


def _build_phrase_index(
    selected: list[tuple[Candidate, bool]],
) -> dict[str, list[tuple[tuple[str, ...], int]]]:
    index: dict[str, list[tuple[tuple[str, ...], int]]] = defaultdict(list)
    for ent_idx, (candidate, _) in enumerate(selected):
        tokens = tuple(candidate.canonical.split())
        index[tokens[0]].append((tokens, ent_idx))
    for entries in index.values():
        entries.sort(key=lambda item: -len(item[0]))
    return index


def _is_contiguous_phrase(
    folded: str,
    matches: list[re.Match[str]],
    start: int,
    size: int,
) -> bool:
    return all(
        _INTRA_PHRASE_SEP_RE.match(folded[matches[k].end() : matches[k + 1].start()]) is not None
        for k in range(start, start + size - 1)
    )


def _find_mentions(
    folded: str,
    index: dict[str, list[tuple[tuple[str, ...], int]]],
) -> list[_Mention]:
    matches = list(TOKEN_RE.finditer(folded))
    words = [m.group() for m in matches]
    mentions: list[_Mention] = []
    i = 0
    while i < len(words):
        hit = None
        for tokens, ent_idx in index.get(words[i], ()):
            size = len(tokens)
            if tuple(words[i : i + size]) == tokens and _is_contiguous_phrase(
                folded, matches, i, size
            ):
                hit = (size, ent_idx)
                break
        if hit is None:
            i += 1
            continue
        size, ent_idx = hit
        mentions.append(_Mention(matches[i].start(), matches[i + size - 1].end(), ent_idx))
        i += size
    return mentions


def _explicit_relation(gap: str) -> tuple[str, bool] | None:
    for pattern, relation, reversed_ in _RELATION_RULES:
        if pattern.search(gap):
            return relation, reversed_
    return None


def _sentence_bounds(folded: str) -> list[tuple[int, int]]:
    bounds: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_BREAK_RE.finditer(folded):
        bounds.append((start, match.start() + 1))
        start = match.end()
    bounds.append((start, len(folded)))
    return bounds


def _record(acc: dict[tuple[int, int, str], _EdgeAcc], key: tuple[int, int, str], weight: float,
            chunk: GraphChunk, excerpt: str) -> None:  # fmt: skip
    entry = acc[key]
    entry.weight += weight
    if weight > entry.best:
        entry.best = weight
        entry.chunk_id = chunk.chunk_id
        entry.page = chunk.page_number
        entry.excerpt = excerpt


def _collect_chunk_edges(
    chunk: GraphChunk,
    folded: str,
    mentions: list[_Mention],
    acc: dict[tuple[int, int, str], _EdgeAcc],
) -> None:
    source_text = chunk.content if len(chunk.content) == len(folded) else folded
    bounds = _sentence_bounds(folded)
    starts = [b[0] for b in bounds]

    def excerpt_at(position: int) -> str:
        lo, hi = bounds[max(bisect_right(starts, position) - 1, 0)]
        return make_excerpt(source_text[lo:hi])

    explicit_pairs: set[tuple[int, int]] = set()
    for first, second in zip(mentions, mentions[1:], strict=False):
        gap = folded[first.end : second.start]
        if first.entity == second.entity or len(gap) > MAX_RELATION_GAP_CHARS:
            continue
        if _SENTENCE_BREAK_RE.search(gap):
            continue
        rule = _explicit_relation(gap)
        if rule is None:
            continue
        relation, reversed_ = rule
        src, tgt = (second.entity, first.entity) if reversed_ else (first.entity, second.entity)
        _record(acc, (src, tgt, relation), _EXPLICIT_WEIGHT, chunk, excerpt_at(first.start))
        explicit_pairs.add((min(src, tgt), max(src, tgt)))

    first_seen: dict[int, _Mention] = {}
    for mention in mentions:
        first_seen.setdefault(mention.entity, mention)
    ranked = sorted(first_seen)[:MAX_ENTITIES_PER_CHUNK]
    sentence_of = {
        ent: bisect_right(starts, m.start) for ent, m in ((e, first_seen[e]) for e in ranked)
    }
    for i, left in enumerate(ranked):
        for right in ranked[i + 1 :]:
            if (left, right) in explicit_pairs:
                continue
            same = sentence_of[left] == sentence_of[right]
            weight = _SAME_SENTENCE_WEIGHT if same else _SAME_CHUNK_WEIGHT
            _record(
                acc, (left, right, CO_OCCURS), weight, chunk, excerpt_at(first_seen[left].start)
            )


def _materialize(
    selected: list[tuple[Candidate, bool]],
    chunk_hits: dict[int, dict[str, int]],
    acc: dict[tuple[int, int, str], _EdgeAcc],
) -> ExtractedGraph:
    entities: list[ExtractedEntity] = []
    for ent_idx, (candidate, has_non_heading) in enumerate(selected):
        hits = chunk_hits.get(ent_idx)
        if not hits:
            continue
        entities.append(
            ExtractedEntity(
                name=candidate.name,
                canonical_name=candidate.canonical,
                entity_type=classify_entity(candidate, has_non_heading),
                chunk_ids=tuple(hits),
                mention_count=sum(hits.values()),
            )
        )
    ranked_edges = sorted(acc.items(), key=lambda item: (-item[1].weight, item[0]))
    edges = [
        ExtractedEdge(
            source=selected[src][0].canonical,
            target=selected[tgt][0].canonical,
            relation=relation,
            weight=round(entry.weight, 3),
            chunk_id=entry.chunk_id,
            page_number=entry.page,
            excerpt=entry.excerpt,
        )
        for (src, tgt, relation), entry in ranked_edges[:MAX_GRAPH_EDGES_PER_DOC]
    ]
    return ExtractedGraph(entities=entities, edges=edges)


def extract_graph(chunks: Sequence[GraphChunk]) -> ExtractedGraph:
    usable = [chunk for chunk in chunks if not is_toc_like_chunk(chunk.content)]
    if not usable:
        return ExtractedGraph()
    folded = [fold(chunk.content) for chunk in usable]
    selected = _select_entities(usable, [TOKEN_RE.findall(text) for text in folded])
    if not selected:
        return ExtractedGraph()

    index = _build_phrase_index(selected)
    chunk_hits: dict[int, dict[str, int]] = defaultdict(dict)
    acc: dict[tuple[int, int, str], _EdgeAcc] = defaultdict(_EdgeAcc)
    for chunk, text in zip(usable, folded, strict=True):
        mentions = _find_mentions(text, index)
        for mention in mentions:
            hits = chunk_hits[mention.entity]
            hits[chunk.chunk_id] = hits.get(chunk.chunk_id, 0) + 1
        _collect_chunk_edges(chunk, text, mentions, acc)
    return _materialize(selected, chunk_hits, acc)
