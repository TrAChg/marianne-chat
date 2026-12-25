import asyncio
import re

from sqlalchemy import and_, bindparam, delete, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Attachment, DocumentChunk, new_uuid
from app.services.rag_chunker import DEFAULT_MAX_CHUNKS, chunk_document_text
from app.services.rag_context import (
    RetrievedSource,
    build_fts5_queries,
    extract_query_tokens,
    format_rag_context,
    make_excerpt,
    normalize_search_text,
)
from app.services.rag_embeddings import (
    EmbeddingService,
    cosine_similarity_packed,
    unpack_embedding,
)

RRF_K = 60
MIN_DENSE_SIMILARITY = 0.25
TOC_SCORE_MULTIPLIER = 0.35
_SQLITE_IN_BATCH_SIZE = 400
_FUZZY_MIN_TRIGRAM_SCORE = 0.45
_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_DOTTED_LEADER_RE = re.compile(r"\.{3,}|(?:\.\s+){2,}\.")
_TOC_NUMBERED_LINE_RE = re.compile(
    r"^\s*(?:(?:chapitre|chapter)\s+)?\d+(?:\.\d+)*\.?\s+\S.+\s+\d{1,4}\s*$",
    flags=re.IGNORECASE,
)
_TOC_TRAILING_PAGE_RE = re.compile(r"(?:\s{2,}|\.{2,}|\t)\d{1,4}\s*$")
_TOC_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:table\s+des\s+matieres|sommaire|table\s+of\s+contents|contents)\s*(?:\n|$)"
)

__all__ = ["RetrievedSource", "format_rag_context", "is_toc_like_chunk"]


def is_toc_like_chunk(content: str) -> bool:
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if len(lines) < 3:
        return False

    dotted_lines = 0
    toc_entry_lines = 0
    for line in lines:
        has_dots = bool(_DOTTED_LEADER_RE.search(line))
        if has_dots:
            dotted_lines += 1
            toc_entry_lines += 1
            continue
        if len(line) <= 120 and (
            _TOC_NUMBERED_LINE_RE.match(line) or _TOC_TRAILING_PAGE_RE.search(line)
        ):
            toc_entry_lines += 1

    total = len(lines)
    if dotted_lines >= 3 and (dotted_lines / total) >= 0.25:
        return True
    if toc_entry_lines >= 4 and (toc_entry_lines / total) >= 0.4:
        return True

    normalized_head = normalize_search_text("\n".join(lines[:6]))
    return bool(_TOC_HEADER_RE.search(normalized_head)) and toc_entry_lines >= 3


async def _delete_fts_rows(db: AsyncSession, chunk_ids: list[str]) -> None:
    if not chunk_ids:
        return
    stmt = text("DELETE FROM document_chunks_fts WHERE chunk_id IN :chunk_ids").bindparams(
        bindparam("chunk_ids", expanding=True)
    )
    for start in range(0, len(chunk_ids), _SQLITE_IN_BATCH_SIZE):
        batch = chunk_ids[start : start + _SQLITE_IN_BATCH_SIZE]
        await db.execute(stmt, {"chunk_ids": batch})


async def delete_chunks_for_attachment(db: AsyncSession, attachment_id: str) -> None:
    stmt = select(DocumentChunk.id).where(DocumentChunk.attachment_id == attachment_id)
    chunk_ids = list((await db.execute(stmt)).scalars())
    if not chunk_ids:
        return
    await _delete_fts_rows(db, chunk_ids)
    await db.execute(delete(DocumentChunk).where(DocumentChunk.attachment_id == attachment_id))


async def delete_chunks_for_conversation(
    db: AsyncSession,
    conversation_id: str,
    client_id: str,
) -> None:
    conv_att_ids = (
        select(Attachment.id)
        .where(
            Attachment.conversation_id == conversation_id,
            Attachment.client_id == client_id,
            Attachment.is_knowledge_base.is_(False),
        )
        .scalar_subquery()
    )
    stmt = select(DocumentChunk.id).where(
        DocumentChunk.client_id == client_id,
        DocumentChunk.is_knowledge_base.is_(False),
        or_(
            DocumentChunk.conversation_id == conversation_id,
            DocumentChunk.attachment_id.in_(conv_att_ids),
        ),
    )
    chunk_ids = list((await db.execute(stmt)).scalars())
    if not chunk_ids:
        return
    await _delete_fts_rows(db, chunk_ids)
    for start in range(0, len(chunk_ids), _SQLITE_IN_BATCH_SIZE):
        batch = chunk_ids[start : start + _SQLITE_IN_BATCH_SIZE]
        await db.execute(delete(DocumentChunk).where(DocumentChunk.id.in_(batch)))


async def index_attachment(
    db: AsyncSession,
    attachment: Attachment,
    embedding_service: EmbeddingService,
    *,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
) -> int:
    chunks = (
        await asyncio.to_thread(
            chunk_document_text, attachment.extracted_text, max_chunks=max_chunks
        )
        if attachment.extracted_text and attachment.extracted_text.strip()
        else []
    )
    if not chunks:
        attachment.chunk_count = 0
        attachment.embedding_status = "none"
        return 0

    vectors = await embedding_service.embed_documents([c.content for c in chunks])
    await delete_chunks_for_attachment(db, attachment.id)

    fts_rows: list[dict[str, str]] = []
    embedded_count = 0
    for idx, chunk in enumerate(chunks):
        chunk_id = new_uuid()
        vec = vectors[idx] if (vectors is not None and idx < len(vectors)) else None
        if vec is not None:
            embedded_count += 1
        db.add(
            DocumentChunk(
                id=chunk_id,
                attachment_id=attachment.id,
                client_id=attachment.client_id,
                conversation_id=attachment.conversation_id,
                is_knowledge_base=attachment.is_knowledge_base,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                content=chunk.content,
                embedding=vec,
            )
        )
        fts_rows.append(
            {"chunk_id": chunk_id, "client_id": attachment.client_id, "content": chunk.content}
        )

    attachment.chunk_count = len(chunks)
    if embedded_count == len(chunks):
        attachment.embedding_status = "indexed"
    elif embedded_count > 0:
        attachment.embedding_status = "partial"
    else:
        attachment.embedding_status = "bm25_only"
    await db.flush()
    await db.execute(
        text(
            "INSERT INTO document_chunks_fts (chunk_id, client_id, content) "
            "VALUES (:chunk_id, :client_id, :content)"
        ),
        fts_rows,
    )
    return len(chunks)


async def link_attachment_chunks_to_conversation(
    db: AsyncSession,
    client_id: str,
    conversation_id: str,
    attachment_ids: list[str],
) -> None:
    if not attachment_ids:
        return
    await db.execute(
        update(DocumentChunk)
        .where(
            DocumentChunk.attachment_id.in_(attachment_ids),
            DocumentChunk.client_id == client_id,
            DocumentChunk.is_knowledge_base.is_(False),
        )
        .values(conversation_id=conversation_id)
    )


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
            )
        )
    return results


async def retrieve_hybrid(
    db: AsyncSession,
    embedding_service: EmbeddingService,
    *,
    client_id: str,
    conversation_id: str,
    query: str,
    top_k: int = 6,
) -> list[RetrievedSource]:
    if not query.strip() or top_k <= 0:
        return []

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

    return _fuse_ranks(candidates_by_id, dense_ranks, bm25_ranks, top_k, fuzzy_ranks=fuzzy_ranks)
