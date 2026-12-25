from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import get_db, get_file_processor
from app.core.config import MODEL_CATALOG
from app.core.personas import DEFAULT_PERSONA_ID, PERSONA_BY_ID
from app.core.session import resolve_client_id
from app.db.models import Attachment, Conversation, Message, utc_now
from app.schemas.api import (
    AttachmentResponse,
    ConversationCreateRequest,
    ConversationDetailResponse,
    ConversationSummaryResponse,
    ConversationUpdateRequest,
    GraphPathResponse,
    MessageResponse,
    RetrievedSourceResponse,
)
from app.services.file_processor import FileProcessor
from app.services.rag_context import deserialize_message_payload
from app.services.rag_store import delete_chunks_for_conversation

router = APIRouter(prefix="/api/conversations", tags=["conversations"])

DEFAULT_CONVERSATION_TITLE = "Nouvelle conversation"


def _validate_persona_id(persona_id: str | None) -> str:
    if not persona_id:
        return DEFAULT_PERSONA_ID
    if persona_id not in PERSONA_BY_ID:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown persona_id '{persona_id}'.",
        )
    return persona_id


def _validate_model_id(model_id: str | None) -> str:
    if not model_id or model_id == "auto":
        return "auto"
    if model_id not in MODEL_CATALOG:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown model_id '{model_id}'.",
        )
    return model_id


def _to_summary(conv: Conversation) -> ConversationSummaryResponse:
    return ConversationSummaryResponse(
        id=conv.id,
        title=conv.title,
        persona_id=conv.persona_id,
        system_prompt=conv.system_prompt,
        model_id=conv.model_id,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


def _to_attachment_response(att: Attachment) -> AttachmentResponse:
    return AttachmentResponse(
        id=att.id,
        filename=att.filename,
        mime_type=att.mime_type,
        size_bytes=att.size_bytes,
        is_image=att.mime_type.startswith("image/"),
        has_extracted_text=bool(att.extracted_text),
        is_knowledge_base=att.is_knowledge_base,
        chunk_count=att.chunk_count,
        embedding_status=att.embedding_status,
        created_at=att.created_at,
    )


def _to_message_response(msg: Message) -> MessageResponse:
    raw_sources, raw_paths = deserialize_message_payload(msg.sources_json)
    return MessageResponse(
        id=msg.id,
        conversation_id=msg.conversation_id,
        role=msg.role,
        content=msg.content,
        model_used=msg.model_used,
        fallback_from=msg.fallback_from,
        created_at=msg.created_at,
        attachments=[_to_attachment_response(att) for att in msg.attachments],
        sources=[RetrievedSourceResponse(**item) for item in raw_sources],
        graph_paths=[GraphPathResponse(**item) for item in raw_paths],
    )


def _to_detail(conv: Conversation) -> ConversationDetailResponse:
    ordered_messages = sorted(conv.messages, key=lambda m: (m.created_at, m.id))
    return ConversationDetailResponse(
        id=conv.id,
        title=conv.title,
        persona_id=conv.persona_id,
        system_prompt=conv.system_prompt,
        model_id=conv.model_id,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=[_to_message_response(msg) for msg in ordered_messages],
    )


@router.get("", response_model=list[ConversationSummaryResponse])
async def list_conversations(
    q: str | None = Query(default=None, max_length=200),
    client_id: str = Depends(resolve_client_id),
    db: AsyncSession = Depends(get_db),
) -> list[ConversationSummaryResponse]:
    stmt = select(Conversation).where(Conversation.client_id == client_id)

    search_term = (q or "").strip()
    if search_term:
        like_pattern = f"%{search_term}%"
        msg_match = (
            select(Message.conversation_id)
            .where(Message.content.ilike(like_pattern))
            .scalar_subquery()
        )
        stmt = stmt.where(
            or_(
                Conversation.title.ilike(like_pattern),
                Conversation.id.in_(msg_match),
            )
        )

    stmt = stmt.order_by(Conversation.updated_at.desc(), Conversation.id.desc())
    result = await db.execute(stmt)
    return [_to_summary(conv) for conv in result.scalars().all()]


@router.post(
    "",
    response_model=ConversationSummaryResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_conversation(
    payload: ConversationCreateRequest | None = None,
    client_id: str = Depends(resolve_client_id),
    db: AsyncSession = Depends(get_db),
) -> ConversationSummaryResponse:
    body = payload or ConversationCreateRequest()
    persona_id = _validate_persona_id(body.persona_id)
    model_id = _validate_model_id(body.model_id)
    title = (body.title or "").strip() or DEFAULT_CONVERSATION_TITLE
    system_prompt = body.system_prompt.strip() if body.system_prompt else None

    conv = Conversation(
        client_id=client_id,
        title=title,
        persona_id=persona_id,
        system_prompt=system_prompt,
        model_id=model_id,
    )
    db.add(conv)
    await db.commit()
    await db.refresh(conv)
    return _to_summary(conv)


@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
async def get_conversation(
    conversation_id: str,
    client_id: str = Depends(resolve_client_id),
    db: AsyncSession = Depends(get_db),
) -> ConversationDetailResponse:
    stmt = (
        select(Conversation)
        .where(
            Conversation.id == conversation_id,
            Conversation.client_id == client_id,
        )
        .options(selectinload(Conversation.messages).selectinload(Message.attachments))
    )
    result = await db.execute(stmt)
    conv = result.scalar_one_or_none()
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    return _to_detail(conv)


@router.patch("/{conversation_id}", response_model=ConversationSummaryResponse)
async def update_conversation(
    conversation_id: str,
    payload: ConversationUpdateRequest,
    client_id: str = Depends(resolve_client_id),
    db: AsyncSession = Depends(get_db),
) -> ConversationSummaryResponse:
    stmt = select(Conversation).where(
        Conversation.id == conversation_id,
        Conversation.client_id == client_id,
    )
    result = await db.execute(stmt)
    conv = result.scalar_one_or_none()
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )

    fields_set = payload.model_fields_set
    if "title" in fields_set and payload.title is not None:
        cleaned_title = payload.title.strip()
        if not cleaned_title:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Title cannot be blank.",
            )
        conv.title = cleaned_title
    if "persona_id" in fields_set:
        conv.persona_id = _validate_persona_id(payload.persona_id)
    if "model_id" in fields_set:
        conv.model_id = _validate_model_id(payload.model_id)
    if "system_prompt" in fields_set:
        conv.system_prompt = (
            payload.system_prompt.strip()
            if payload.system_prompt and payload.system_prompt.strip()
            else None
        )

    conv.updated_at = utc_now()
    await db.commit()
    await db.refresh(conv)
    return _to_summary(conv)


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(
    conversation_id: str,
    client_id: str = Depends(resolve_client_id),
    db: AsyncSession = Depends(get_db),
    file_processor: FileProcessor = Depends(get_file_processor),
) -> None:
    stmt = (
        select(Conversation)
        .where(
            Conversation.id == conversation_id,
            Conversation.client_id == client_id,
        )
        .options(selectinload(Conversation.attachments))
    )
    result = await db.execute(stmt)
    conv = result.scalar_one_or_none()
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )

    storage_paths = [att.storage_path for att in conv.attachments]
    await delete_chunks_for_conversation(db, conversation_id, client_id)
    await db.delete(conv)
    await db.commit()

    for path in storage_paths:
        await file_processor.delete_file(path)
