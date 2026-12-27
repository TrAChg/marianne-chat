import asyncio
import re

from sqlalchemy import and_, bindparam, or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Attachment, DocumentChunk
from app.services.query_intent import is_global_overview_query
from app.services.rag_context import (
    DETAIL_CONTEXT_BUDGET_CHARS,
    MAX_RAG_CONTEXT_CHARS,
    RetrievedSource,
    build_fts5_queries,
    extract_query_tokens,
    format_document_outline,
    format_rag_context,
    make_excerpt,
    normalize_search_text,
)
from app.services.rag_embeddings import (
    EmbeddingService,
    cosine_similarity_packed,
    unpack_embedding,
)
from app.services.rag_expansion import expand_neighbor_chunks
from app.services.rag_indexing import (
    backfill_attachment_embeddings,
    delete_chunks_for_attachment,
    delete_chunks_for_conversation,
    index_attachment,
    index_attachment_fast,
    link_attachment_chunks_to_conversation,
)
from app.services.toc_detection import is_toc_like_chunk

RRF_K = 60
MIN_DENSE_SIMILARITY = 0.25
TOC_SCORE_MULTIPLIER = 0.35
_SQLITE_IN_BATCH_SIZE = 400
_FUZZY_MIN_TRIGRAM_SCORE = 0.45
_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)

__all__ = [
    "MAX_RAG_CONTEXT_CHARS",
    "RetrievedSource",
    "backfill_attachment_embeddings",
    "delete_chunks_for_attachment",
    "delete_chunks_for_conversation",
    "expand_neighbor_chunks",
    "format_document_outline",
    "format_rag_context",
    "index_attachment",
    "index_attachment_fast",
    "is_toc_like_chunk",
    "link_attachment_chunks_to_conversation",
    "load_scoped_document_outline",
    "retrieve_global_overview",
    "retrieve_hybrid",
]


async def _query_bm25_ranks(
    db: AsyncSession,
    client_id: str,
    candidate_ids: list[str],
    fts_query: str,
    limit: int,
) -> dict[str, int]:
    if not fts_query or not candidate_ids:
        return {}

    stmt = text(
        "SELECT chunk_id, bm25(document_chunks_fts) AS rank_score "
        "FROM document_chunks_fts "
        "WHERE client_id = :client_id "
        "AND chunk_id IN :chunk_ids "
        "AND document_chunks_fts MATCH :fts_query "
        "ORDER BY rank_score ASC "
        "LIMIT :limit"
    ).bindparams(bindparam("chunk_ids", expanding=True))

    scored: list[tuple[float, str]] = []
    for start in range(0, len(candidate_ids), _SQLITE_IN_BATCH_SIZE):
        params = {
            "client_id": client_id,
            "chunk_ids": candidate_ids[start : start + _SQLITE_IN_BATCH_SIZE],
            "fts_query": fts_query,
            "limit": limit,
        }
        rows = (await db.execute(stmt, params)).fetchall()
        scored.extend((float(row[1]), str(row[0])) for row in rows)

    scored.sort(key=lambda item: (item[0], item[1]))
    return {chunk_id: rank for rank, (_, chunk_id) in enumerate(scored[:limit], start=1)}


def _merge_bm25_passes(
    strict_ranks: dict[str, int],
    broad_ranks: dict[str, int],
    limit: int,
) -> dict[str, int]:
    if not strict_ranks:
        return broad_ranks
    merged: dict[str, int] = {}
    rank = 1
    for chunk_id, _ in sorted(strict_ranks.items(), key=lambda item: item[1]):
        merged[chunk_id] = rank
        rank += 1
        if len(merged) >= limit:
            return merged
    for chunk_id, _ in sorted(broad_ranks.items(), key=lambda item: item[1]):
        if chunk_id not in merged:
            merged[chunk_id] = rank
            rank += 1
            if len(merged) >= limit:
                break
    return merged


def _char_trigrams(word: str) -> set[str]:
    padded = f" {word} "
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def _best_token_fuzzy_score(
    query_tok: str,
    query_trigrams: set[str],
    doc_words: set[str],
) -> float:
    if query_tok in doc_words:
        return 1.0
    best = 0.0
    q_len = len(query_tok)
    for word in doc_words:
        if q_len >= 5 and word.startswith(query_tok):
            return 0.9
        if q_len < 4 or abs(len(word) - q_len) > 3:
            continue
        if word[:2] != query_tok[:2] and word[-2:] != query_tok[-2:]:
            continue
        w_trigrams = _char_trigrams(word)
        union_size = len(query_trigrams | w_trigrams)
        if union_size == 0:
            continue
        jaccard = len(query_trigrams & w_trigrams) / union_size
        if jaccard >= _FUZZY_MIN_TRIGRAM_SCORE and jaccard > best:
            best = jaccard
    return best


def _compute_fuzzy_ranks(
    candidates: list[tuple[str, int, str]],
    query_tokens: list[str],
    limit: int,
) -> dict[str, int]:
    normalized_tokens = [normalize_search_text(tok) for tok in query_tokens]
    normalized_tokens = [tok for tok in normalized_tokens if len(tok) >= 2]
    if not normalized_tokens:
        return {}

    token_trigrams = [(tok, _char_trigrams(tok)) for tok in normalized_tokens]
    scored: list[tuple[float, int, str]] = []
    for chunk_id, chunk_index, content in candidates:
        doc_words = set(_WORD_RE.findall(normalize_search_text(content)))
        if not doc_words:
            continue
        total_score = 0.0
        for tok, tg in token_trigrams:
            total_score += _best_token_fuzzy_score(tok, tg, doc_words)
        if total_score >= _FUZZY_MIN_TRIGRAM_SCORE:
            scored.append((total_score, chunk_index, chunk_id))

    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    return {chunk_id: rank for rank, (_, _, chunk_id) in enumerate(scored[:limit], start=1)}


def _compute_dense_ranks(
    candidates: list[tuple[str, int, bytes]],
    query_blob: bytes,
    limit: int,
) -> dict[str, int]:
    query_vec = unpack_embedding(query_blob)
    scored: list[tuple[float, int, str]] = []
    for chunk_id, chunk_index, embedding in candidates:
        similarity = cosine_similarity_packed(query_vec, embedding)
        if similarity >= MIN_DENSE_SIMILARITY:
            scored.append((similarity, chunk_index, chunk_id))

    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    return {chunk_id: rank for rank, (_, _, chunk_id) in enumerate(scored[:limit], start=1)}


def _fuse_ranks(
    candidates_by_id: dict[str, tuple[DocumentChunk, str]],
    dense_ranks: dict[str, int],
    bm25_ranks: dict[str, int],
    top_k: int,
    fuzzy_ranks: dict[str, int] | None = None,
) -> list[RetrievedSource]:
    fuzzy = fuzzy_ranks or {}
    matched_ids = set(dense_ranks) | set(bm25_ranks) | set(fuzzy)
    if not matched_ids:
        return []

    has_dense = bool(dense_ranks)
    fused: list[tuple[float, int, str, str]] = []
    for chunk_id in matched_ids:
        chunk = candidates_by_id[chunk_id][0]
        d_rank = dense_ranks.get(chunk_id)
        b_rank = bm25_ranks.get(chunk_id)
        f_rank = fuzzy.get(chunk_id)
        effective_d_rank = d_rank
        if effective_d_rank is None and has_dense and chunk.embedding is None:
            effective_d_rank = b_rank if b_rank is not None else f_rank
        score = (
            (1.0 / (RRF_K + effective_d_rank) if effective_d_rank else 0.0)
            + (1.0 / (RRF_K + b_rank) if b_rank else 0.0)
            + (0.65 / (RRF_K + f_rank) if f_rank else 0.0)
        )
        if is_toc_like_chunk(chunk.content):
            score *= TOC_SCORE_MULTIPLIER
        has_lexical = bool(b_rank or f_rank)
        mode = "hybrid" if (d_rank and has_lexical) else ("dense" if d_rank else "bm25")
        fused.append((score, chunk.chunk_index, chunk_id, mode))

    fused.sort(key=lambda item: (-item[0], item[1], item[2]))

    results: list[RetrievedSource] = []
    for idx, (score, _, chunk_id, mode) in enumerate(fused[:top_k], start=1):
        chunk, filename = candidates_by_id[chunk_id]
        results.append(
            RetrievedSource(
                index=idx,
                chunk_id=chunk.id,
                attachment_id=chunk.attachment_id,
                filename=filename,
                page_number=chunk.page_number,
                excerpt=make_excerpt(chunk.content),
                score=round(score, 6),
                retrieval_mode=mode,
                content=chunk.content,
                chunk_index=chunk.chunk_index,
            )
        )
    return results


async def _load_scoped_attachment_outlines(
    db: AsyncSession,
    client_id: str,
    conversation_id: str | None,
) -> list[tuple[str, str, str | None]]:
    stmt = (
        select(Attachment.id, Attachment.filename, Attachment.outline_json)
        .where(Attachment.client_id == client_id)
        .order_by(Attachment.created_at.asc(), Attachment.id.asc())
    )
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
    return [(str(r[0]), str(r[1]), str(r[2]) if r[2] else None) for r in rows]


async def load_scoped_document_outline(
    db: AsyncSession,
    client_id: str,
    conversation_id: str | None,
) -> str:
    scoped = await _load_scoped_attachment_outlines(db, client_id, conversation_id)
    outlines = [(name, raw) for _, name, raw in scoped if raw]
    return format_document_outline(outlines)


def _sample_even_indices(total: int, count: int) -> list[int]:
    if total <= 0 or count <= 0:
        return []
    if count >= total:
        return list(range(total))
    if count == 1:
        return [0]
    indices: list[int] = []
    seen: set[int] = set()
    for i in range(count):
        idx = round(i * (total - 1) / (count - 1))
        if idx not in seen:
            seen.add(idx)
            indices.append(idx)
    return indices


def _allocate_overview_quotas(counts: list[int], target: int) -> list[int]:
    budget = min(max(0, target), sum(counts))
    quotas = [0] * len(counts)
    remaining = budget
    for idx, count in enumerate(counts):
        if count > 0 and remaining > 0:
            quotas[idx] = 1
            remaining -= 1

    spare = [count - quota for count, quota in zip(counts, quotas, strict=True)]
    total_spare = sum(spare)
    if remaining <= 0 or total_spare <= 0:
        return quotas

    raw_shares = [remaining * s / total_spare for s in spare]
    added = [min(spare[i], int(raw_shares[i])) for i in range(len(counts))]
    quotas = [q + inc for q, inc in zip(quotas, added, strict=True)]
    remaining -= sum(added)
    remainders = sorted(
        (i for i in range(len(counts)) if quotas[i] < counts[i]),
        key=lambda i: (-(raw_shares[i] - added[i]), i),
    )
    for i in remainders[:remaining]:
        quotas[i] += 1
    return quotas


async def retrieve_global_overview(
    db: AsyncSession,
    *,
    client_id: str,
    conversation_id: str | None,
    top_k: int = 10,
) -> tuple[list[RetrievedSource], str]:
    scoped = await _load_scoped_attachment_outlines(db, client_id, conversation_id)
    if not scoped or top_k <= 0:
        return [], ""
    document_outline = format_document_outline([(name, raw) for _, name, raw in scoped if raw])
    att_ids = [att_id for att_id, _, _ in scoped]
    filenames = {att_id: name for att_id, name, _ in scoped}
    stmt = (
        select(DocumentChunk)
        .where(DocumentChunk.client_id == client_id, DocumentChunk.attachment_id.in_(att_ids))
        .order_by(DocumentChunk.attachment_id.asc(), DocumentChunk.chunk_index.asc())
    )
    chunks = list((await db.execute(stmt)).scalars().all())
    if not chunks:
        return [], document_outline

    by_att: dict[str, list[DocumentChunk]] = {att_id: [] for att_id in att_ids}
    for chunk in chunks:
        by_att.setdefault(chunk.attachment_id, []).append(chunk)

    sample_ids = [att_id for att_id in att_ids if by_att.get(att_id)]
    target = max(top_k, 8)
    quotas = _allocate_overview_quotas([len(by_att[att_id]) for att_id in sample_ids], target)
    chosen: list[DocumentChunk] = []
    for att_id, quota in zip(sample_ids, quotas, strict=True):
        if quota <= 0:
            continue
        group = by_att[att_id]
        for idx in _sample_even_indices(len(group), quota):
            chosen.append(group[idx])

    sources = [
        RetrievedSource(
            index=idx,
            chunk_id=chunk.id,
            attachment_id=chunk.attachment_id,
            filename=filenames.get(chunk.attachment_id, ""),
            page_number=chunk.page_number,
            excerpt=make_excerpt(chunk.content),
            score=1.0,
            retrieval_mode="global_overview",
            content=chunk.content,
            chunk_index=chunk.chunk_index,
        )
        for idx, chunk in enumerate(chosen, start=1)
    ]
    return sources, document_outline


async def retrieve_hybrid(
    db: AsyncSession,
    embedding_service: EmbeddingService,
    *,
    client_id: str,
    conversation_id: str,
    query: str,
    top_k: int = 10,
    expand_neighbors: bool = False,
) -> list[RetrievedSource]:
    if not query.strip() or top_k <= 0:
        return []
    if is_global_overview_query(query):
        sources, _ = await retrieve_global_overview(
            db, client_id=client_id, conversation_id=conversation_id, top_k=top_k
        )
        return sources

    stmt = (
        select(DocumentChunk, Attachment.filename)
        .join(Attachment, DocumentChunk.attachment_id == Attachment.id)
        .where(
            DocumentChunk.client_id == client_id,
            Attachment.client_id == client_id,
            or_(
                DocumentChunk.is_knowledge_base.is_(True),
                and_(
                    DocumentChunk.conversation_id == conversation_id,
                    Attachment.message_id.is_not(None),
                ),
            ),
        )
    )
    rows = list((await db.execute(stmt)).all())
    if not rows:
        return []

    candidates: list[tuple[DocumentChunk, str]] = [(row[0], str(row[1])) for row in rows]
    candidates_by_id = {chunk.id: (chunk, filename) for chunk, filename in candidates}
    candidate_ids = list(candidates_by_id)
    branch_limit = max(top_k * 4, 20)

    dense_inputs = [
        (chunk.id, chunk.chunk_index, chunk.embedding)
        for chunk, _ in candidates
        if chunk.embedding is not None
    ]
    query_blob = await embedding_service.embed_query(query) if dense_inputs else None
    dense_ranks = (
        await asyncio.to_thread(_compute_dense_ranks, dense_inputs, query_blob, branch_limit)
        if query_blob is not None
        else {}
    )

    and_query, or_query = build_fts5_queries(query)
    strict_ranks = (
        await _query_bm25_ranks(db, client_id, candidate_ids, and_query, branch_limit)
        if and_query
        else {}
    )
    broad_ranks = await _query_bm25_ranks(db, client_id, candidate_ids, or_query, branch_limit)
    bm25_ranks = _merge_bm25_passes(strict_ranks, broad_ranks, branch_limit)

    fuzzy_ranks: dict[str, int] = {}
    if or_query and ((and_query and not strict_ranks) or len(bm25_ranks) < top_k):
        query_tokens = extract_query_tokens(query)
        fuzzy_inputs = [(chunk.id, chunk.chunk_index, chunk.content) for chunk, _ in candidates]
        fuzzy_ranks = await asyncio.to_thread(
            _compute_fuzzy_ranks, fuzzy_inputs, query_tokens, branch_limit
        )

    ranked = _fuse_ranks(candidates_by_id, dense_ranks, bm25_ranks, top_k, fuzzy_ranks=fuzzy_ranks)
    if expand_neighbors:
        return await expand_neighbor_chunks(
            db,
            client_id,
            ranked,
            query=query,
            max_context_chars=DETAIL_CONTEXT_BUDGET_CHARS,
        )
    return ranked
