import json
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import anyio

from app.core.config import model_supports_multimodal
from app.db.database import DatabaseManager
from app.db.models import Conversation, Message, utc_now
from app.services.file_processor import FileProcessor
from app.services.graph_paths import GraphPath
from app.services.llm_client import (
    ChatAttachment,
    ChatMessage,
    LLMError,
    LLMService,
    StreamEvent,
    StreamMetaEvent,
    StreamTokenEvent,
)
from app.services.rag_context import RetrievedSource, serialize_sources
from app.services.visual_grounding import VisualPageRef

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


@dataclass(frozen=True)
class AssistantStreamContext:
    db_manager: DatabaseManager
    llm_service: LLMService
    conversation_id: str
    user_message_id: str
    chat_history: list[ChatMessage]
    system_prompt: str
    requested_model: str
    should_auto_title: bool
    first_user_prompt: str
    sources: list[RetrievedSource] = field(default_factory=list)
    graph_paths: list[GraphPath] = field(default_factory=list)
    visual_pages: list[VisualPageRef] = field(default_factory=list)


@dataclass
class _AssistantStreamState:
    assistant_message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    accumulated: list[str] = field(default_factory=list)
    model_used: str | None = None
    fallback_from: str | None = None
    persisted: bool = False


def format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def build_chat_messages(
    messages: list[Message],
    file_processor: FileProcessor,
    *,
    omitted_attachment_ids: set[str] | None = None,
) -> list[ChatMessage]:
    ordered = sorted(messages, key=lambda m: (m.created_at, m.id))
    omitted_ids = omitted_attachment_ids or set()
    result: list[ChatMessage] = []
    for msg in ordered:
        chat_attachments: list[ChatAttachment] = []
        for att in msg.attachments:
            is_indexed_doc = (
                att.id in omitted_ids
                and att.chunk_count > 0
                and not att.mime_type.startswith("image/")
            )
            if is_indexed_doc:
                chat_attachments.append(
                    ChatAttachment(
                        filename=att.filename,
                        mime_type=att.mime_type,
                        indexed_in_rag=True,
                    )
                )
                continue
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


async def _persist_assistant_message(
    ctx: AssistantStreamContext,
    state: _AssistantStreamState,
) -> None:
    if state.persisted:
        return
    content = "".join(state.accumulated)
    if not content:
        return
    with anyio.CancelScope(shield=True):
        async with ctx.db_manager.session_factory() as session:
            conv = await session.get(Conversation, ctx.conversation_id)
            if conv is None:
                state.persisted = True
                return
            assistant_msg = Message(
                id=state.assistant_message_id,
                conversation_id=ctx.conversation_id,
                role="assistant",
                content=content,
                model_used=state.model_used,
                fallback_from=state.fallback_from,
                sources_json=(
                    serialize_sources(ctx.sources, ctx.graph_paths)
                    if (ctx.sources or ctx.graph_paths)
                    else None
                ),
            )
            session.add(assistant_msg)
            conv.updated_at = utc_now()
            await session.commit()
            state.persisted = True


async def _maybe_auto_title_sse(ctx: AssistantStreamContext) -> str | None:
    if not (ctx.should_auto_title and ctx.first_user_prompt):
        return None
    generated_title = await ctx.llm_service.generate_title(ctx.first_user_prompt)
    async with ctx.db_manager.session_factory() as session:
        conv = await session.get(Conversation, ctx.conversation_id)
        if conv is not None:
            conv.title = generated_title
            conv.updated_at = utc_now()
            await session.commit()
    return format_sse(
        "title",
        {"conversation_id": ctx.conversation_id, "title": generated_title},
    )


def _format_stream_event(
    ctx: AssistantStreamContext,
    state: _AssistantStreamState,
    event: StreamEvent,
) -> str | None:
    if isinstance(event, StreamMetaEvent):
        state.model_used = event.model_used
        state.fallback_from = event.fallback_from
        return format_sse(
            "meta",
            {
                "conversation_id": ctx.conversation_id,
                "user_message_id": ctx.user_message_id,
                "assistant_message_id": state.assistant_message_id,
                "model_used": state.model_used,
                "requested_model": event.requested_model,
                "fallback_from": state.fallback_from,
            },
        )
    if isinstance(event, StreamTokenEvent):
        state.accumulated.append(event.text)
        return format_sse("token", {"text": event.text})
    return None


async def stream_assistant_response(ctx: AssistantStreamContext) -> AsyncIterator[str]:
    state = _AssistantStreamState()
    try:
        async for event in ctx.llm_service.stream_chat(
            messages=ctx.chat_history,
            system_prompt=ctx.system_prompt,
            requested_model=ctx.requested_model,
        ):
            frame = _format_stream_event(ctx, state, event)
            if frame is not None:
                yield frame
                if isinstance(event, StreamMetaEvent):
                    visual_pages = (
                        ctx.visual_pages if model_supports_multimodal(event.model_used) else []
                    )
                    if ctx.sources or ctx.graph_paths or visual_pages:
                        sources_payload: dict[str, Any] = {
                            "sources": [source.to_public_dict() for source in ctx.sources],
                            "graph_paths": [path.to_public_dict() for path in ctx.graph_paths],
                        }
                        if visual_pages:
                            sources_payload["visual_pages"] = [
                                vp.to_public_dict() for vp in visual_pages
                            ]
                        yield format_sse("sources", sources_payload)

        await _persist_assistant_message(ctx, state)

        title_frame = await _maybe_auto_title_sse(ctx)
        if title_frame is not None:
            yield title_frame

        yield format_sse(
            "done",
            {
                "conversation_id": ctx.conversation_id,
                "message_id": state.assistant_message_id,
                "model_used": state.model_used,
                "fallback_from": state.fallback_from,
                "finish_reason": "stop",
            },
        )
    except LLMError as exc:
        await _persist_assistant_message(ctx, state)
        yield format_sse("error", {"code": exc.code, "message": exc.message})
    except Exception:
        await _persist_assistant_message(ctx, state)
        yield format_sse(
            "error",
            {
                "code": "internal_error",
                "message": "An unexpected error occurred while generating the response.",
            },
        )
    finally:
        await _persist_assistant_message(ctx, state)
