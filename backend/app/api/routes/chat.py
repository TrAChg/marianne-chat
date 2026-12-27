from dataclasses import dataclass

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import (
    enforce_rate_limit,
    get_db,
    get_db_manager,
    get_embedding_service,
    get_file_processor,
    get_llm_service,
    get_settings_dep,
)
from app.api.routes.conversations import (
    DEFAULT_CONVERSATION_TITLE,
    _validate_model_id,
    _validate_persona_id,
)
from app.core.config import Settings
from app.core.personas import resolve_system_prompt
from app.core.session import resolve_client_id
from app.db.database import DatabaseManager
from app.db.models import Attachment, Conversation, Message, utc_now
from app.schemas.api import RegenerateMessageRequest, RetrievalMode, SendMessageStreamRequest
from app.services.chat_stream import (
    SSE_HEADERS,
    AssistantStreamContext,
    build_chat_messages,
    stream_assistant_response,
)
from app.services.file_processor import FileProcessor
from app.services.graph_store import GraphPath, retrieve_graph_rag
from app.services.llm_client import LLMService
from app.services.query_intent import is_chitchat_or_meta_query, is_global_overview_query
from app.services.rag_embeddings import EmbeddingService
from app.services.rag_store import (
    RetrievedSource,
    format_rag_context,
    link_attachment_chunks_to_conversation,
    load_scoped_document_outline,
    retrieve_hybrid,
)
from app.services.visual_grounding import prepare_visual_grounding

router = APIRouter(prefix="/api/conversations", tags=["chat"])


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


def _apply_conversation_overrides(
    conv: Conversation,
    payload: SendMessageStreamRequest | RegenerateMessageRequest,
) -> None:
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


async def _truncate_for_replacement(
    db: AsyncSession,
    ordered_messages: list[Message],
    replace_message_id: str,
) -> list[Message]:
    target_index = next(
        (idx for idx, m in enumerate(ordered_messages) if m.id == replace_message_id),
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
    for old_msg in ordered_messages[target_index:]:
        await db.delete(old_msg)
    await db.flush()
    return ordered_messages[:target_index]


async def _resolve_message_attachments(
    db: AsyncSession,
    conversation_id: str,
    client_id: str,
    attachment_ids: list[str],
) -> list[Attachment]:
    unique_attachment_ids = list(dict.fromkeys(attachment_ids))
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

    attachments: list[Attachment] = []
    for att_id in unique_attachment_ids:
        att = found_by_id.get(att_id)
        if att is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Attachment '{att_id}' not found.",
            )
        if att.is_knowledge_base:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Knowledge Base documents are automatically available across conversations.",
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
    return attachments


@dataclass(frozen=True)
class _RagPromptRequest:
    client_id: str
    conversation_id: str
    query: str
    base_system_prompt: str
    retrieval_mode: RetrievalMode
    top_k: int


def _resolve_retrieval_mode(
    retrieval_mode: RetrievalMode | None,
    use_rag: bool,
) -> RetrievalMode:
    if retrieval_mode is not None:
        return retrieval_mode
    return "rag" if use_rag else "off"


def _omitted_attachment_ids(
    messages: list[Message],
    sources: list[RetrievedSource],
    *,
    retrieval_mode: RetrievalMode,
    query: str,
) -> set[str]:
    omitted = {source.attachment_id for source in sources}
    if retrieval_mode != "off" and is_chitchat_or_meta_query(query):
        omitted.update(att.id for msg in messages for att in msg.attachments if att.chunk_count > 0)
    return omitted


async def _prepare_rag_context(
    db: AsyncSession,
    embedding_service: EmbeddingService,
    req: _RagPromptRequest,
) -> tuple[str, list[RetrievedSource], list[GraphPath]]:
    if req.retrieval_mode == "off" or is_chitchat_or_meta_query(req.query):
        return req.base_system_prompt, [], []
    if req.retrieval_mode == "graphrag":
        sources, graph_paths = await retrieve_graph_rag(
            db,
            embedding_service,
            client_id=req.client_id,
            conversation_id=req.conversation_id,
            query=req.query,
            top_k=req.top_k,
            expand_neighbors=True,
        )
    else:
        sources = await retrieve_hybrid(
            db,
            embedding_service,
            client_id=req.client_id,
            conversation_id=req.conversation_id,
            query=req.query,
            top_k=req.top_k,
            expand_neighbors=True,
        )
        graph_paths = []
    document_outline = (
        await load_scoped_document_outline(db, req.client_id, req.conversation_id)
        if is_global_overview_query(req.query)
        else ""
    )
    if not sources and not graph_paths and not document_outline:
        return req.base_system_prompt, [], []
    rag_block = format_rag_context(sources, graph_paths, document_outline=document_outline)
    combined = f"{req.base_system_prompt}\n\n{rag_block}" if req.base_system_prompt else rag_block
    return combined, sources, graph_paths


@router.post(
    "/{conversation_id}/messages/stream",
    dependencies=[Depends(enforce_rate_limit)],
)
async def stream_message(
    conversation_id: str,
    payload: SendMessageStreamRequest,
    client_id: str = Depends(resolve_client_id),
    db: AsyncSession = Depends(get_db),
    db_manager: DatabaseManager = Depends(get_db_manager),
    file_processor: FileProcessor = Depends(get_file_processor),
    llm_service: LLMService = Depends(get_llm_service),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    settings: Settings = Depends(get_settings_dep),
) -> StreamingResponse:
    conv = await _load_conversation_with_messages(db, conversation_id, client_id)

    content = payload.content.strip()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Message content cannot be blank.",
        )

    _apply_conversation_overrides(conv, payload)

    ordered_messages = sorted(conv.messages, key=lambda m: (m.created_at, m.id))
    kept_messages = (
        await _truncate_for_replacement(db, ordered_messages, payload.replace_message_id)
        if payload.replace_message_id
        else list(ordered_messages)
    )

    attachments = (
        await _resolve_message_attachments(db, conversation_id, client_id, payload.attachment_ids)
        if payload.attachment_ids
        else []
    )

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

    linked_ids = [att.id for att in attachments]
    await link_attachment_chunks_to_conversation(db, client_id, conversation_id, linked_ids)

    conv.updated_at = utc_now()
    await db.commit()

    refreshed_conv = await _load_conversation_with_messages(db, conversation_id, client_id)
    base_system_prompt = resolve_system_prompt(
        refreshed_conv.persona_id, refreshed_conv.system_prompt
    )
    retrieval_mode = _resolve_retrieval_mode(payload.retrieval_mode, payload.use_rag)
    effective_system_prompt, sources, graph_paths = await _prepare_rag_context(
        db,
        embedding_service,
        _RagPromptRequest(
            client_id=client_id,
            conversation_id=conversation_id,
            query=content,
            base_system_prompt=base_system_prompt,
            retrieval_mode=retrieval_mode,
            top_k=settings.RAG_TOP_K,
        ),
    )
    chat_history = await build_chat_messages(
        refreshed_conv.messages,
        file_processor,
        omitted_attachment_ids=_omitted_attachment_ids(
            refreshed_conv.messages,
            sources,
            retrieval_mode=retrieval_mode,
            query=content,
        ),
    )
    chat_history, visual_pages = await prepare_visual_grounding(
        db,
        file_processor,
        chat_history,
        client_id=client_id,
        sources=sources,
        query=content,
    )
    should_auto_title = (
        len(kept_messages) == 0 and refreshed_conv.title == DEFAULT_CONVERSATION_TITLE
    )

    return StreamingResponse(
        stream_assistant_response(
            AssistantStreamContext(
                db_manager=db_manager,
                llm_service=llm_service,
                conversation_id=conversation_id,
                user_message_id=user_message.id,
                chat_history=chat_history,
                system_prompt=effective_system_prompt,
                requested_model=refreshed_conv.model_id,
                should_auto_title=should_auto_title,
                first_user_prompt=content,
                sources=sources,
                graph_paths=graph_paths,
                visual_pages=visual_pages,
            )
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
    client_id: str = Depends(resolve_client_id),
    db: AsyncSession = Depends(get_db),
    db_manager: DatabaseManager = Depends(get_db_manager),
    file_processor: FileProcessor = Depends(get_file_processor),
    llm_service: LLMService = Depends(get_llm_service),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    settings: Settings = Depends(get_settings_dep),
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
        _apply_conversation_overrides(conv, payload)

    for old_msg in ordered_messages[target_index:]:
        await db.delete(old_msg)

    conv.updated_at = utc_now()
    await db.commit()

    refreshed_conv = await _load_conversation_with_messages(db, conversation_id, client_id)
    base_system_prompt = resolve_system_prompt(
        refreshed_conv.persona_id, refreshed_conv.system_prompt
    )
    retrieval_mode = _resolve_retrieval_mode(
        payload.retrieval_mode if payload is not None else None,
        payload.use_rag if payload is not None else True,
    )
    effective_system_prompt, sources, graph_paths = await _prepare_rag_context(
        db,
        embedding_service,
        _RagPromptRequest(
            client_id=client_id,
            conversation_id=conversation_id,
            query=preceding_user.content,
            base_system_prompt=base_system_prompt,
            retrieval_mode=retrieval_mode,
            top_k=settings.RAG_TOP_K,
        ),
    )
    chat_history = await build_chat_messages(
        refreshed_conv.messages,
        file_processor,
        omitted_attachment_ids=_omitted_attachment_ids(
            refreshed_conv.messages,
            sources,
            retrieval_mode=retrieval_mode,
            query=preceding_user.content,
        ),
    )
    chat_history, visual_pages = await prepare_visual_grounding(
        db,
        file_processor,
        chat_history,
        client_id=client_id,
        sources=sources,
        query=preceding_user.content,
    )

    return StreamingResponse(
        stream_assistant_response(
            AssistantStreamContext(
                db_manager=db_manager,
                llm_service=llm_service,
                conversation_id=conversation_id,
                user_message_id=preceding_user.id,
                chat_history=chat_history,
                system_prompt=effective_system_prompt,
                requested_model=refreshed_conv.model_id,
                should_auto_title=False,
                first_user_prompt=preceding_user.content,
                sources=sources,
                graph_paths=graph_paths,
                visual_pages=visual_pages,
            )
        ),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
