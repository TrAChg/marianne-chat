import asyncio
import logging

from sqlalchemy import bindparam, delete, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import DatabaseManager
from app.db.models import Attachment, DocumentChunk, new_uuid
from app.services.graph_extractor import GraphChunk
from app.services.graph_index import (
    delete_graph_for_attachment,
    index_attachment_graph,
    link_graph_to_conversation,
)
from app.services.rag_chunker import DEFAULT_MAX_CHUNKS, chunk_document_text
from app.services.rag_embeddings import (
    EMBED_BATCH_SIZE,
    EMBED_MAX_TOKENS_PER_BATCH,
    EmbeddingService,
    estimate_token_count,
)

logger = logging.getLogger(__name__)
_SQLITE_IN_BATCH_SIZE = 400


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
    await delete_graph_for_attachment(db, attachment_id)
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


def _resolve_embedding_status(
    total_chunks: int,
    embedded_count: int,
    *,
    run_embeddings: bool,
    is_configured: bool,
) -> str:
    if not run_embeddings:
        return "indexing" if is_configured else "bm25_only"
    if embedded_count == total_chunks:
        return "indexed"
    if embedded_count > 0:
        return "partial"
    return "bm25_only"


async def index_attachment(
    db: AsyncSession,
    attachment: Attachment,
    embedding_service: EmbeddingService,
    *,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
    run_embeddings: bool = True,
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

    vectors = (
        await embedding_service.embed_documents([c.content for c in chunks])
        if run_embeddings
        else None
    )
    await delete_chunks_for_attachment(db, attachment.id)

    fts_rows: list[dict[str, str]] = []
    graph_chunks: list[GraphChunk] = []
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
        graph_chunks.append(GraphChunk(chunk_id, chunk.page_number, chunk.content))
        fts_rows.append(
            {"chunk_id": chunk_id, "client_id": attachment.client_id, "content": chunk.content}
        )

    attachment.chunk_count = len(chunks)
    attachment.embedding_status = _resolve_embedding_status(
        len(chunks),
        embedded_count,
        run_embeddings=run_embeddings,
        is_configured=embedding_service.is_configured,
    )
    await db.flush()
    await db.execute(
        text(
            "INSERT INTO document_chunks_fts (chunk_id, client_id, content) "
            "VALUES (:chunk_id, :client_id, :content)"
        ),
        fts_rows,
    )
    await index_attachment_graph(db, attachment, graph_chunks)
    return len(chunks)


async def index_attachment_fast(
    db: AsyncSession,
    attachment: Attachment,
    embedding_service: EmbeddingService,
    *,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
) -> int:
    return await index_attachment(
        db,
        attachment,
        embedding_service,
        max_chunks=max_chunks,
        run_embeddings=False,
    )


def _group_chunk_batches(rows: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
    batches: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    current_tokens = 0
    for chunk_id, content in rows:
        item_tokens = estimate_token_count(content)
        if current and (
            len(current) >= EMBED_BATCH_SIZE
            or current_tokens + item_tokens > EMBED_MAX_TOKENS_PER_BATCH
        ):
            batches.append(current)
            current = []
            current_tokens = 0
        current.append((chunk_id, content))
        current_tokens += item_tokens
    if current:
        batches.append(current)
    return batches


async def _load_pending_chunks(
    db_manager: DatabaseManager,
    attachment_id: str,
) -> tuple[int, list[tuple[str, str]]] | None:
    async with db_manager.session_factory() as session:
        attachment = await session.get(Attachment, attachment_id)
        if attachment is None:
            return None
        stmt = (
            select(DocumentChunk.id, DocumentChunk.content, DocumentChunk.embedding)
            .where(DocumentChunk.attachment_id == attachment_id)
            .order_by(DocumentChunk.chunk_index.asc())
        )
        rows = (await session.execute(stmt)).all()
        total = len(rows)
        pending = [(str(r[0]), str(r[1])) for r in rows if r[2] is None]
        return total, pending


async def _persist_batch_vectors(
    db_manager: DatabaseManager,
    attachment_id: str,
    batch_ids: list[str],
    vectors: list[bytes],
) -> bool:
    async with db_manager.session_factory() as session:
        if await session.get(Attachment, attachment_id) is None:
            return False
        for chunk_id, vec in zip(batch_ids, vectors, strict=True):
            await session.execute(
                update(DocumentChunk)
                .where(
                    DocumentChunk.id == chunk_id,
                    DocumentChunk.attachment_id == attachment_id,
                )
                .values(embedding=vec)
            )
        await session.commit()
        return True


async def _finalize_embedding_status(
    db_manager: DatabaseManager,
    attachment_id: str,
    total_chunks: int,
    embedded_count: int,
) -> None:
    async with db_manager.session_factory() as session:
        attachment = await session.get(Attachment, attachment_id)
        if attachment is None:
            return
        if embedded_count >= total_chunks and total_chunks > 0:
            attachment.embedding_status = "indexed"
        elif embedded_count > 0:
            attachment.embedding_status = "partial"
        else:
            attachment.embedding_status = "bm25_only"
        await session.commit()


async def backfill_attachment_embeddings(
    db_manager: DatabaseManager,
    attachment_id: str,
    embedding_service: EmbeddingService,
) -> None:
    if not embedding_service.is_configured:
        return
    embedded_count = 0
    total_chunks = 0
    try:
        loaded = await _load_pending_chunks(db_manager, attachment_id)
        if loaded is None:
            return
        total_chunks, pending = loaded
        if total_chunks == 0:
            return
        embedded_count = total_chunks - len(pending)

        for batch in _group_chunk_batches(pending):
            batch_ids = [cid for cid, _ in batch]
            batch_texts = [content for _, content in batch]
            vectors = await embedding_service.embed_document_batch(batch_texts)
            if vectors is None or len(vectors) != len(batch_ids):
                break
            still_exists = await _persist_batch_vectors(
                db_manager, attachment_id, batch_ids, vectors
            )
            if not still_exists:
                return
            embedded_count += len(vectors)

        await _finalize_embedding_status(db_manager, attachment_id, total_chunks, embedded_count)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.warning(
            "Background embedding backfill failed for attachment %s",
            attachment_id,
            exc_info=True,
        )
        try:
            await _finalize_embedding_status(
                db_manager, attachment_id, total_chunks, embedded_count
            )
        except Exception:
            logger.debug("Could not finalize status after backfill failure", exc_info=True)


async def link_attachment_chunks_to_conversation(
    db: AsyncSession,
    client_id: str,
    conversation_id: str,
    attachment_ids: list[str],
) -> None:
    if not attachment_ids:
        return
    await link_graph_to_conversation(db, client_id, conversation_id, attachment_ids)
    await db.execute(
        update(DocumentChunk)
        .where(
            DocumentChunk.attachment_id.in_(attachment_ids),
            DocumentChunk.client_id == client_id,
            DocumentChunk.is_knowledge_base.is_(False),
        )
        .values(conversation_id=conversation_id)
    )
