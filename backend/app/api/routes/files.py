import re
import unicodedata
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import (
    enforce_rate_limit,
    get_db,
    get_db_manager,
    get_embedding_service,
    get_file_processor,
    get_settings_dep,
    schedule_background_task,
)
from app.core.config import Settings
from app.core.session import CLIENT_ID_HEADER, resolve_client_id
from app.db.database import DatabaseManager
from app.db.models import Attachment
from app.schemas.api import AttachmentResponse, AttachmentTextResponse
from app.services.file_processor import ALLOWED_MIME_TYPES, FileProcessor
from app.services.rag_embeddings import EmbeddingService
from app.services.rag_store import backfill_attachment_embeddings, index_attachment_fast

router = APIRouter(prefix="/api/files", tags=["files"])
_SESSION_VARY_HEADER = f"{CLIENT_ID_HEADER}, Cookie"


def _build_inline_content_disposition(filename: str) -> str:
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", "", filename).strip()
    cleaned = cleaned.replace("/", "_").replace("\\", "_")
    if not cleaned:
        cleaned = "document"

    ascii_candidate = (
        unicodedata.normalize("NFKD", cleaned).encode("ascii", "ignore").decode("ascii")
    )
    ascii_safe = re.sub(r'["\\;]+', "_", ascii_candidate).strip()
    if not ascii_safe or ascii_safe.strip(".") == "":
        ascii_safe = "document"

    header = f'inline; filename="{ascii_safe}"'
    if any(ord(ch) > 127 for ch in cleaned):
        encoded = quote(cleaned, safe="-._~")
        header = f"{header}; filename*=UTF-8''{encoded}"
    return header


async def _get_owned_attachment(
    db: AsyncSession,
    attachment_id: str,
    client_id: str,
) -> Attachment:
    stmt = select(Attachment).where(
        Attachment.id == attachment_id,
        Attachment.client_id == client_id,
    )
    attachment = (await db.execute(stmt)).scalar_one_or_none()
    if attachment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Attachment not found.",
        )
    return attachment


@router.post(
    "/upload",
    response_model=AttachmentResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_rate_limit)],
)
async def upload_file(
    request: Request,
    file: UploadFile = File(...),
    client_id: str = Depends(resolve_client_id),
    db: AsyncSession = Depends(get_db),
    db_manager: DatabaseManager = Depends(get_db_manager),
    file_processor: FileProcessor = Depends(get_file_processor),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    settings: Settings = Depends(get_settings_dep),
) -> AttachmentResponse:
    processed = await file_processor.process_upload(file, client_id)

    attachment = Attachment(
        id=processed.attachment_id,
        client_id=client_id,
        filename=processed.filename,
        mime_type=processed.mime_type,
        size_bytes=processed.size_bytes,
        storage_path=processed.storage_path,
        extracted_text=processed.extracted_text,
        outline_json=processed.outline_json,
    )
    db.add(attachment)
    if attachment.extracted_text:
        await index_attachment_fast(
            db,
            attachment,
            embedding_service,
            max_chunks=settings.RAG_MAX_CHUNKS_PER_DOC,
        )
    await db.commit()
    await db.refresh(attachment)
    if attachment.embedding_status == "indexing":
        schedule_background_task(
            request,
            backfill_attachment_embeddings(db_manager, attachment.id, embedding_service),
        )

    return AttachmentResponse(
        id=attachment.id,
        filename=attachment.filename,
        mime_type=attachment.mime_type,
        size_bytes=attachment.size_bytes,
        is_image=attachment.mime_type.startswith("image/"),
        has_extracted_text=bool(attachment.extracted_text),
        is_knowledge_base=attachment.is_knowledge_base,
        chunk_count=attachment.chunk_count,
        embedding_status=attachment.embedding_status,
        created_at=attachment.created_at,
    )


@router.get("/{attachment_id}/content")
async def get_attachment_content(
    attachment_id: str,
    response: Response,
    client_id: str = Depends(resolve_client_id),
    db: AsyncSession = Depends(get_db),
    file_processor: FileProcessor = Depends(get_file_processor),
) -> Response:
    attachment = await _get_owned_attachment(db, attachment_id, client_id)

    if attachment.mime_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported attachment media type.",
        )

    data = await file_processor.read_bytes(attachment.storage_path)
    if data is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Attachment file is no longer available on disk.",
        )

    content_response = Response(
        content=data,
        media_type=attachment.mime_type,
        headers={
            "Content-Disposition": _build_inline_content_disposition(attachment.filename),
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, max-age=3600",
            "Vary": _SESSION_VARY_HEADER,
        },
    )
    for cookie_header in response.headers.getlist("set-cookie"):
        content_response.headers.append("set-cookie", cookie_header)
    return content_response


@router.get("/{attachment_id}/text", response_model=AttachmentTextResponse)
async def get_attachment_text(
    attachment_id: str,
    response: Response,
    client_id: str = Depends(resolve_client_id),
    db: AsyncSession = Depends(get_db),
    file_processor: FileProcessor = Depends(get_file_processor),
) -> AttachmentTextResponse:
    attachment = await _get_owned_attachment(db, attachment_id, client_id)
    available_on_disk = await file_processor.file_exists(attachment.storage_path)
    response.headers["Vary"] = _SESSION_VARY_HEADER

    return AttachmentTextResponse(
        id=attachment.id,
        filename=attachment.filename,
        mime_type=attachment.mime_type,
        extracted_text=attachment.extracted_text,
        available_on_disk=available_on_disk,
    )
