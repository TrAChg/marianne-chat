import re
from collections import defaultdict
from dataclasses import replace

from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Attachment, DocumentChunk
from app.services.rag_context import (
    DETAIL_CONTEXT_BUDGET_CHARS,
    RetrievedSource,
    enforce_context_budget,
    make_excerpt,
    normalize_search_text,
    sort_sources_reading_order,
)

_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_COMPREHENSIVE_QUERY_TOKENS: frozenset[str] = frozenset(
    {
        "all",
        "tout",
        "tous",
        "toutes",
        "toute",
        "complete",
        "complet",
        "full",
        "detail",
        "details",
        "detaille",
        "detailles",
        "explain",
        "explique",
        "expliquer",
        "contenu",
        "content",
        "entire",
        "entier",
        "entiere",
        "integral",
        "integrale",
    }
)


def _resolve_neighbor_window(query: str, window: int | None) -> int:
    if window is not None:
        return max(0, window)
    tokens = set(_WORD_RE.findall(normalize_search_text(query)))
    return 2 if tokens & _COMPREHENSIVE_QUERY_TOKENS else 1


async def _fetch_neighbor_rows(
    db: AsyncSession,
    client_id: str,
    wanted_by_att: dict[str, set[int]],
) -> dict[tuple[str, int], tuple[DocumentChunk, str]]:
    if not wanted_by_att:
        return {}
    conditions = [
        and_(
            DocumentChunk.attachment_id == att_id,
            DocumentChunk.chunk_index.in_(sorted(indices)),
        )
        for att_id, indices in wanted_by_att.items()
        if indices
    ]
    if not conditions:
        return {}
    stmt = (
        select(DocumentChunk, Attachment.filename)
        .join(Attachment, DocumentChunk.attachment_id == Attachment.id)
        .where(
            DocumentChunk.client_id == client_id,
            Attachment.client_id == client_id,
            or_(*conditions),
        )
    )
    rows = (await db.execute(stmt)).all()
    return {(chunk.attachment_id, chunk.chunk_index): (chunk, str(fname)) for chunk, fname in rows}


async def expand_neighbor_chunks(
    db: AsyncSession,
    client_id: str,
    sources: list[RetrievedSource],
    *,
    query: str = "",
    window: int | None = None,
    max_anchors: int = 3,
    max_context_chars: int = DETAIL_CONTEXT_BUDGET_CHARS,
) -> list[RetrievedSource]:
    if not sources:
        return []

    radius = _resolve_neighbor_window(query, window)
    anchors = sources[:max_anchors]
    wanted_by_att: dict[str, set[int]] = defaultdict(set)
    anchor_requests: list[tuple[RetrievedSource, int, int]] = []
    for anchor in anchors:
        if anchor.chunk_index is None:
            continue
        for dist in range(1, radius + 1):
            for delta in (-dist, dist):
                target_idx = anchor.chunk_index + delta
                if target_idx >= 0:
                    wanted_by_att[anchor.attachment_id].add(target_idx)
                    anchor_requests.append((anchor, target_idx, dist))

    fetched = await _fetch_neighbor_rows(db, client_id, wanted_by_att) if radius > 0 else {}
    seen_ids = {s.chunk_id for s in sources}
    expanded: list[RetrievedSource] = list(sources)
    for anchor, target_idx, dist in anchor_requests:
        hit = fetched.get((anchor.attachment_id, target_idx))
        if hit is None:
            continue
        chunk, filename = hit
        if chunk.id in seen_ids:
            continue
        seen_ids.add(chunk.id)
        expanded.append(
            RetrievedSource(
                index=0,
                chunk_id=chunk.id,
                attachment_id=chunk.attachment_id,
                filename=filename,
                page_number=chunk.page_number,
                excerpt=make_excerpt(chunk.content),
                score=round(anchor.score * (0.9 if dist == 1 else 0.8), 6),
                retrieval_mode="neighbor",
                content=chunk.content,
                chunk_index=chunk.chunk_index,
            )
        )

    budgeted = enforce_context_budget(expanded, max_context_chars=max_context_chars)
    ordered = sort_sources_reading_order(budgeted)
    return [replace(source, index=idx) for idx, source in enumerate(ordered, start=1)]
