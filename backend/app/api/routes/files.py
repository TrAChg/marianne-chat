from fastapi import APIRouter, Depends, File, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import enforce_rate_limit, get_client_id, get_db, get_file_processor
from app.db.models import Attachment
from app.schemas.api import AttachmentResponse
from app.services.file_processor import FileProcessor

router = APIRouter(prefix="/api/files", tags=["files"])


@router.post(
    "/upload",
    response_model=AttachmentResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_rate_limit)],
)
async def upload_file(
    file: UploadFile = File(...),
    client_id: str = Depends(get_client_id),
    db: AsyncSession = Depends(get_db),
    file_processor: FileProcessor = Depends(get_file_processor),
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
    )
    db.add(attachment)
    await db.commit()
    await db.refresh(attachment)

    return AttachmentResponse(
        id=attachment.id,
        filename=attachment.filename,
        mime_type=attachment.mime_type,
        size_bytes=attachment.size_bytes,
        is_image=attachment.mime_type.startswith("image/"),
        has_extracted_text=bool(attachment.extracted_text),
        created_at=attachment.created_at,
    )
