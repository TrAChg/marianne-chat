from typing import Any

from sqlalchemy import bindparam, delete, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Attachment, DocumentChunk, new_uuid
from app.services.rag_chunker import DEFAULT_MAX_CHUNKS, chunk_document_text
from app.services.rag_context import (
    RetrievedSource,
    format_rag_context,
    make_excerpt,
    sanitize_fts5_query,
)
from app.services.rag_embeddings import (
    EmbeddingService,
    cosine_similarity_packed,
    unpack_embedding,
)

RRF_K = 60
MIN_DENSE_SIMILARITY = 0.25
_SQLITE_IN_BATCH_SIZE = 400

__all__ = ["RetrievedSource", "format_rag_context"]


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
    await db.execute(delete(DocumentChunk).where(DocumentChunk.id.in_(chunk_ids)))


async def index_attachment(
    db: AsyncSession,
    attachment: Attachment,
    embedding_service: EmbeddingService,
    *,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
) -> int:
    chunks = (
        chunk_document_text(attachment.extracted_text, max_chunks=max_chunks)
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
    for idx, chunk in enumerate(chunks):
        chunk_id = new_uuid()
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
                embedding=vectors[idx] if vectors is not None else None,
            )
        )
        fts_rows.append(
            {"chunk_id": chunk_id, "client_id": attachment.client_id, "content": chunk.content}
        )

    attachment.chunk_count = len(chunks)
    attachment.embedding_status = "indexed" if vectors is not None else "bm25_only"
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


def _compute_dense_ranks(
    candidates: list[tuple[DocumentChunk, str]],
    query_blob: bytes | None,
    limit: int,
) -> dict[str, int]:
    if query_blob is None:
        return {}
    query_vec = unpack_embedding(query_blob)
    scored: list[tuple[float, int, str]] = []
    for chunk, _ in candidates:
        if chunk.embedding is None:
            continue
        similarity = cosine_similarity_packed(query_vec, chunk.embedding)
        if similarity >= MIN_DENSE_SIMILARITY:
            scored.append((similarity, chunk.chunk_index, chunk.id))

    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    return {chunk_id: rank for rank, (_, _, chunk_id) in enumerate(scored[:limit], start=1)}


def _fuse_ranks(
    candidates_by_id: dict[str, tuple[DocumentChunk, str]],
    dense_ranks: dict[str, int],
    bm25_ranks: dict[str, int],
    top_k: int,
) -> list[RetrievedSource]:
    matched_ids = set(dense_ranks) | set(bm25_ranks)
    if not matched_ids:
        return []

    fused: list[tuple[float, int, str, str]] = []
    for chunk_id in matched_ids:
        d_rank = dense_ranks.get(chunk_id)
        b_rank = bm25_ranks.get(chunk_id)
        score = (1.0 / (RRF_K + d_rank) if d_rank else 0.0) + (
            1.0 / (RRF_K + b_rank) if b_rank else 0.0
        )
        mode = "hybrid" if (d_rank and b_rank) else ("dense" if d_rank else "bm25")
        chunk = candidates_by_id[chunk_id][0]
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
    attachment_ids: list[str] | None = None,
    top_k: int = 5,
) -> list[RetrievedSource]:
    if not query.strip() or top_k <= 0:
        return []

    scope_clauses: list[Any] = [
        DocumentChunk.is_knowledge_base.is_(True),
        DocumentChunk.conversation_id == conversation_id,
    ]
    if attachment_ids:
        scope_clauses.append(DocumentChunk.attachment_id.in_(attachment_ids))

    stmt = (
        select(DocumentChunk, Attachment.filename)
        .join(Attachment, DocumentChunk.attachment_id == Attachment.id)
        .where(
            DocumentChunk.client_id == client_id,
            Attachment.client_id == client_id,
            or_(*scope_clauses),
        )
    )
    rows = list((await db.execute(stmt)).all())
    if not rows:
        return []

    candidates: list[tuple[DocumentChunk, str]] = [(row[0], str(row[1])) for row in rows]
    candidates_by_id = {chunk.id: (chunk, filename) for chunk, filename in candidates}
    branch_limit = max(top_k * 4, 20)

    has_vectors = any(chunk.embedding is not None for chunk, _ in candidates)
    query_blob = await embedding_service.embed_query(query) if has_vectors else None
    dense_ranks = _compute_dense_ranks(candidates, query_blob, branch_limit)

    fts_query = sanitize_fts5_query(query)
    bm25_ranks = await _query_bm25_ranks(
        db, client_id, list(candidates_by_id), fts_query, branch_limit
    )
    return _fuse_ranks(candidates_by_id, dense_ranks, bm25_ranks, top_k)
