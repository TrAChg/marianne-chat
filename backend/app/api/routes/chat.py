import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import anyio
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import (
    enforce_rate_limit,
    get_client_id,
    get_db,
    get_db_manager,
    get_file_processor,
    get_llm_service,
)
from app.api.routes.conversations import (
    DEFAULT_CONVERSATION_TITLE,
    _validate_model_id,
    _validate_persona_id,
)
from app.core.personas import resolve_system_prompt
from app.db.database import DatabaseManager
from app.db.models import Attachment, Conversation, Message, utc_now
from app.schemas.api import RegenerateMessageRequest, SendMessageStreamRequest
from app.services.file_processor import FileProcessor
from app.services.llm_client import (
    ChatAttachment,
    ChatMessage,
    LLMError,
    LLMService,
    StreamMetaEvent,
    StreamTokenEvent,
)

router = APIRouter(prefix="/api/conversations", tags=["chat"])

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _build_chat_messages(
    messages: list[Message],
    file_processor: FileProcessor,
) -> list[ChatMessage]:
    ordered = sorted(messages, key=lambda m: (m.created_at, m.id))
    result: list[ChatMessage] = []
    for msg in ordered:
        chat_attachments: list[ChatAttachment] = []
        for att in msg.attachments:
            raw_bytes = await file_processor.read_bytes(att.storage_path)
            chat_attachments.append(
                ChatAttachment(
                    filename=att.filename,
                    mime_type=att.mime_type,
                    data=raw_bytes,
                    extracted_text=att.extracted_text,
                )
            )
        result.append(
            ChatMessage(
                role=msg.role,
                content=msg.content,
                attachments=chat_attachments,
            )
        )
    return result


async def _load_conversation_with_messages(
    db: AsyncSession,
    conversation_id: str,
    client_id: str,
) -> Conversation:
    stmt = (
        select(Conversation)
        .where(
            Conversation.id == conversation_id,
            Conversation.client_id == client_id,
        )
        .options(selectinload(Conversation.messages).selectinload(Message.attachments))
        .execution_options(populate_existing=True)
    )
    result = await db.execute(stmt)
    conv = result.scalar_one_or_none()
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    return conv


async def _stream_assistant_response(
    *,
    db_manager: DatabaseManager,
    llm_service: LLMService,
    conversation_id: str,
    user_message_id: str,
    chat_history: list[ChatMessage],
    system_prompt: str,
    requested_model: str,
    should_auto_title: bool,
    first_user_prompt: str,
) -> AsyncIterator[str]:
    assistant_message_id = str(uuid.uuid4())
    accumulated: list[str] = []
    model_used: str | None = None
    fallback_from: str | None = None
    persisted = False

    async def _persist_assistant_message() -> None:
        nonlocal persisted
        if persisted:
            return
        content = "".join(accumulated)
        if not content:
            return
        with anyio.CancelScope(shield=True):
            async with db_manager.session_factory() as session:
                conv = await session.get(Conversation, conversation_id)
                if conv is None:
                    persisted = True
                    return
                assistant_msg = Message(
                    id=assistant_message_id,
                    conversation_id=conversation_id,
                    role="assistant",
                    content=content,
                    model_used=model_used,
                    fallback_from=fallback_from,
                )
                session.add(assistant_msg)
                conv.updated_at = utc_now()
                await session.commit()
                persisted = True

    try:
        async for event in llm_service.stream_chat(
            messages=chat_history,
            system_prompt=system_prompt,
            requested_model=requested_model,
        ):
            if isinstance(event, StreamMetaEvent):
                model_used = event.model_used
                fallback_from = event.fallback_from
                yield _format_sse(
                    "meta",
                    {
                        "conversation_id": conversation_id,
                        "user_message_id": user_message_id,
                        "assistant_message_id": assistant_message_id,
                        "model_used": model_used,
                        "requested_model": event.requested_model,
                        "fallback_from": fallback_from,
                    },
                )
            elif isinstance(event, StreamTokenEvent):
                accumulated.append(event.text)
                yield _format_sse("token", {"text": event.text})

        await _persist_assistant_message()

        if should_auto_title and first_user_prompt:
            generated_title = await llm_service.generate_title(first_user_prompt)
            async with db_manager.session_factory() as session:
                conv = await session.get(Conversation, conversation_id)
                if conv is not None:
                    conv.title = generated_title
                    conv.updated_at = utc_now()
                    await session.commit()
            yield _format_sse(
                "title",
                {
                    "conversation_id": conversation_id,
                    "title": generated_title,
                },
            )

        yield _format_sse(
            "done",
            {
                "conversation_id": conversation_id,
                "message_id": assistant_message_id,
                "model_used": model_used,
                "fallback_from": fallback_from,
                "finish_reason": "stop",
            },
        )
    except LLMError as exc:
        await _persist_assistant_message()
        yield _format_sse("error", {"code": exc.code, "message": exc.message})
    except Exception:
        await _persist_assistant_message()
        yield _format_sse(
            "error",
            {
                "code": "internal_error",
                "message": "An unexpected error occurred while generating the response.",
            },
        )
    finally:
        await _persist_assistant_message()


@router.post(
    "/{conversation_id}/messages/stream",
    dependencies=[Depends(enforce_rate_limit)],
)
async def stream_message(
    conversation_id: str,
    payload: SendMessageStreamRequest,
    client_id: str = Depends(get_client_id),
    db: AsyncSession = Depends(get_db),
    db_manager: DatabaseManager = Depends(get_db_manager),
    file_processor: FileProcessor = Depends(get_file_processor),
    llm_service: LLMService = Depends(get_llm_service),
) -> StreamingResponse:
    conv = await _load_conversation_with_messages(db, conversation_id, client_id)

    content = payload.content.strip()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Message content cannot be blank.",
        )

    fields_set = payload.model_fields_set
    if "persona_id" in fields_set and payload.persona_id is not None:
        conv.persona_id = _validate_persona_id(payload.persona_id)
    if "model_id" in fields_set and payload.model_id is not None:
        conv.model_id = _validate_model_id(payload.model_id)
    if "system_prompt" in fields_set:
        conv.system_prompt = (
            payload.system_prompt.strip()
            if payload.system_prompt and payload.system_prompt.strip()
            else None
        )

    ordered_messages = sorted(conv.messages, key=lambda m: (m.created_at, m.id))
    kept_messages = list(ordered_messages)

    if payload.replace_message_id:
        target_index = next(
            (idx for idx, m in enumerate(ordered_messages) if m.id == payload.replace_message_id),
            None,
        )
        if target_index is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Message to replace was not found in this conversation.",
            )
        if ordered_messages[target_index].role != "user":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only user messages can be edited and replaced.",
            )
        to_delete = ordered_messages[target_index:]
        kept_messages = ordered_messages[:target_index]
        for old_msg in to_delete:
            await db.delete(old_msg)
        await db.flush()

    attachments: list[Attachment] = []
    if payload.attachment_ids:
        unique_attachment_ids = list(dict.fromkeys(payload.attachment_ids))
        att_stmt = (
            select(Attachment)
            .where(
                Attachment.id.in_(unique_attachment_ids),
                Attachment.client_id == client_id,
            )
            .execution_options(populate_existing=True)
        )
        att_result = await db.execute(att_stmt)
        found_by_id = {att.id: att for att in att_result.scalars().all()}
        for att_id in unique_attachment_ids:
            att = found_by_id.get(att_id)
            if att is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Attachment '{att_id}' not found.",
                )
            if att.conversation_id not in (None, conversation_id):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Attachment '{att_id}' belongs to another conversation.",
                )
            if att.message_id is not None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Attachment '{att_id}' is already linked to another message.",
                )
            attachments.append(att)

    user_message = Message(
        conversation_id=conversation_id,
        role="user",
        content=content,
    )
    db.add(user_message)
    await db.flush()

    for att in attachments:
        att.conversation_id = conversation_id
        att.message_id = user_message.id

    conv.updated_at = utc_now()
    await db.commit()

    refreshed_conv = await _load_conversation_with_messages(db, conversation_id, client_id)
    chat_history = await _build_chat_messages(refreshed_conv.messages, file_processor)
    effective_system_prompt = resolve_system_prompt(
        refreshed_conv.persona_id, refreshed_conv.system_prompt
    )
    should_auto_title = (
        len(kept_messages) == 0 and refreshed_conv.title == DEFAULT_CONVERSATION_TITLE
    )

    return StreamingResponse(
        _stream_assistant_response(
            db_manager=db_manager,
            llm_service=llm_service,
            conversation_id=conversation_id,
            user_message_id=user_message.id,
            chat_history=chat_history,
            system_prompt=effective_system_prompt,
            requested_model=refreshed_conv.model_id,
            should_auto_title=should_auto_title,
            first_user_prompt=content,
        ),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@router.post(
    "/{conversation_id}/messages/{message_id}/regenerate",
    dependencies=[Depends(enforce_rate_limit)],
)
async def regenerate_message(
    conversation_id: str,
    message_id: str,
    payload: RegenerateMessageRequest | None = None,
    client_id: str = Depends(get_client_id),
    db: AsyncSession = Depends(get_db),
    db_manager: DatabaseManager = Depends(get_db_manager),
    file_processor: FileProcessor = Depends(get_file_processor),
    llm_service: LLMService = Depends(get_llm_service),
) -> StreamingResponse:
    conv = await _load_conversation_with_messages(db, conversation_id, client_id)
    ordered_messages = sorted(conv.messages, key=lambda m: (m.created_at, m.id))

    target_index = next(
        (idx for idx, m in enumerate(ordered_messages) if m.id == message_id),
        None,
    )
    if target_index is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message not found in this conversation.",
        )
    if ordered_messages[target_index].role != "assistant":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only assistant messages can be regenerated.",
        )

    kept_messages = ordered_messages[:target_index]
    preceding_user = next(
        (msg for msg in reversed(kept_messages) if msg.role == "user"),
        None,
    )
    if preceding_user is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No preceding user message found to regenerate from.",
        )

    if payload is not None:
        fields_set = payload.model_fields_set
        if "persona_id" in fields_set and payload.persona_id is not None:
            conv.persona_id = _validate_persona_id(payload.persona_id)
        if "model_id" in fields_set and payload.model_id is not None:
            conv.model_id = _validate_model_id(payload.model_id)
        if "system_prompt" in fields_set:
            conv.system_prompt = (
                payload.system_prompt.strip()
                if payload.system_prompt and payload.system_prompt.strip()
                else None
            )

    for old_msg in ordered_messages[target_index:]:
        await db.delete(old_msg)

    conv.updated_at = utc_now()
    await db.commit()

    refreshed_conv = await _load_conversation_with_messages(db, conversation_id, client_id)
    chat_history = await _build_chat_messages(refreshed_conv.messages, file_processor)
    effective_system_prompt = resolve_system_prompt(
        refreshed_conv.persona_id, refreshed_conv.system_prompt
    )

    return StreamingResponse(
        _stream_assistant_response(
            db_manager=db_manager,
            llm_service=llm_service,
            conversation_id=conversation_id,
            user_message_id=preceding_user.id,
            chat_history=chat_history,
            system_prompt=effective_system_prompt,
            requested_model=refreshed_conv.model_id,
            should_auto_title=False,
            first_user_prompt=preceding_user.content,
        ),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
