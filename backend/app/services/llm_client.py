import asyncio
import contextlib
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.core.config import MODEL_CATALOG, Settings, model_supports_multimodal
from app.services.llm_errors import (
    LLMError,
    LLMUnavailableError,
)
from app.services.llm_errors import (
    format_user_friendly_llm_error as _format_user_friendly_llm_error,
)

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = {404, 408, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class ChatAttachment:
    filename: str
    mime_type: str
    data: bytes | None = None
    extracted_text: str | None = None
    indexed_in_rag: bool = False
    is_visual_page: bool = False


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str
    attachments: list[ChatAttachment] = field(default_factory=list)


@dataclass(frozen=True)
class StreamMetaEvent:
    model_used: str
    requested_model: str
    fallback_from: str | None = None


@dataclass(frozen=True)
class StreamTokenEvent:
    text: str


StreamEvent = StreamMetaEvent | StreamTokenEvent


def fallback_title_from_prompt(prompt: str) -> str:
    cleaned = re.sub(r"^[#>*`\-\s]+", "", re.sub(r"\s+", " ", prompt).strip())
    if not cleaned:
        return "Nouvelle conversation"
    words = cleaned.split(" ")
    short = " ".join(words[:6])
    if len(short) > 60:
        return short[:57].rstrip(" ,;:-") + "…"
    return short.rstrip(" ,;:-") + "…" if len(words) > 6 else short


def _sanitize_generated_title(raw: str, prompt: str) -> str:
    first_line = raw.strip().splitlines()[0] if raw.strip() else ""
    cleaned = re.sub(r"\s+", " ", first_line.strip(" \"'«»`*_#:-."))
    return cleaned[:80] if cleaned else fallback_title_from_prompt(prompt)


def _append_attachment_parts(
    parts: list[types.Part],
    att: ChatAttachment,
    supports_multimodal: bool,
) -> None:
    if att.is_visual_page:
        if supports_multimodal and att.data:
            parts.append(
                types.Part.from_text(text=f"[Page visuelle extraite du PDF : {att.filename}]")
            )
            parts.append(types.Part.from_bytes(data=att.data, mime_type=att.mime_type))
        return
    if att.indexed_in_rag:
        parts.append(
            types.Part.from_text(text=f"[Document indexé pour recherche RAG: {att.filename}]")
        )
        return
    if (
        supports_multimodal
        and att.data
        and (att.mime_type.startswith("image/") or att.mime_type == "application/pdf")
    ):
        parts.append(types.Part.from_text(text=f"[Pièce jointe: {att.filename}]"))
        parts.append(types.Part.from_bytes(data=att.data, mime_type=att.mime_type))
    elif att.extracted_text:
        text_block = (
            f"[Document joint: {att.filename}]\n"
            f"{att.extracted_text}\n"
            f"[Fin du document: {att.filename}]"
        )
        parts.append(types.Part.from_text(text=text_block))
    elif att.mime_type.startswith("image/"):
        parts.append(
            types.Part.from_text(
                text=f"[Image jointe: {att.filename} — contenu visuel indisponible "
                "sur le modèle texte de secours]"
            )
        )
    else:
        parts.append(
            types.Part.from_text(text=f"[Document joint: {att.filename} — aucun texte extractible]")
        )


def _build_model_contents(
    model_id: str,
    messages: list[ChatMessage],
    system_prompt: str,
) -> tuple[list[types.Content], str | None]:
    spec = MODEL_CATALOG.get(model_id)
    supports_multimodal = model_supports_multimodal(model_id)
    supports_system_instruction = spec.supports_system_instruction if spec else True

    contents: list[types.Content] = []
    system_prefix_injected = False

    for msg in messages:
        role = "model" if msg.role == "assistant" else "user"
        parts: list[types.Part] = []

        if role == "user" and not supports_system_instruction and not system_prefix_injected:
            if system_prompt:
                parts.append(
                    types.Part.from_text(text=f"Instructions système:\n{system_prompt}\n\n---\n")
                )
            system_prefix_injected = True

        for att in msg.attachments:
            _append_attachment_parts(parts, att, supports_multimodal)

        if msg.content:
            parts.append(types.Part.from_text(text=msg.content))

        if parts:
            contents.append(types.Content(role=role, parts=parts))

    effective_system_instruction = (
        system_prompt if (supports_system_instruction and system_prompt) else None
    )
    return contents, effective_system_instruction


def _is_retryable_exception(exc: Exception) -> bool:
    if isinstance(exc, LLMError):
        return exc.retryable
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError, OSError)):
        return True
    if isinstance(exc, genai_errors.APIError):
        return exc.code in RETRYABLE_STATUS_CODES
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    return isinstance(status_code, int) and status_code in RETRYABLE_STATUS_CODES


class LLMService:
    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.settings.GEMINI_API_KEY:
            raise LLMError(
                "GEMINI_API_KEY is not configured on the server.",
                code="missing_api_key",
                retryable=False,
            )
        self._client = genai.Client(api_key=self.settings.GEMINI_API_KEY)
        return self._client

    async def _raw_stream(
        self,
        model_id: str,
        messages: list[ChatMessage],
        system_prompt: str,
    ) -> AsyncIterator[str]:
        client = self._get_client()
        contents, system_instruction = _build_model_contents(model_id, messages, system_prompt)

        config_kwargs: dict[str, Any] = {}
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction

        config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None
        stream = await client.aio.models.generate_content_stream(
            model=model_id,
            contents=contents,
            config=config,
        )
        async for chunk in stream:
            text = getattr(chunk, "text", None)
            if text:
                yield text

    async def _pull_next_chunk(self, iterator: AsyncIterator[str], timeout: float) -> str | None:
        try:
            return await asyncio.wait_for(anext(iterator), timeout=timeout)
        except StopAsyncIteration:
            return None

    async def _await_first_chunk(self, iterator: AsyncIterator[str], model_id: str) -> str:
        while True:
            chunk = await self._pull_next_chunk(
                iterator, self.settings.LLM_FIRST_TOKEN_TIMEOUT_SECONDS
            )
            if chunk is None:
                raise LLMError(
                    f"Model {model_id} returned an empty response.",
                    code="empty_response",
                    retryable=True,
                )
            if chunk:
                return chunk

    async def _iter_remaining_tokens(
        self,
        iterator: AsyncIterator[str],
        model_id: str,
        started_at: float,
    ) -> AsyncIterator[StreamTokenEvent]:
        while True:
            elapsed = time.monotonic() - started_at
            remaining = self.settings.LLM_REQUEST_TIMEOUT_SECONDS - elapsed
            if remaining <= 0:
                raise TimeoutError(f"Model {model_id} exceeded request timeout.")
            chunk = await self._pull_next_chunk(iterator, remaining)
            if chunk is None:
                return
            if chunk:
                yield StreamTokenEvent(text=chunk)

    @staticmethod
    def _handle_stream_error(model_id: str, exc: Exception, emitted_any: bool) -> None:
        if emitted_any:
            logger.warning("Stream interrupted mid-response on %s: %s", model_id, exc)
            raise LLMError(
                "The model stream was interrupted before completion.",
                code="stream_interrupted",
                retryable=False,
            ) from exc

        if not _is_retryable_exception(exc):
            if isinstance(exc, LLMError):
                raise exc
            logger.warning("Non-retryable upstream LLM error on %s: %s", model_id, exc)
            raise LLMError(
                _format_user_friendly_llm_error(exc),
                code="upstream_error",
                retryable=False,
            ) from exc

        logger.warning("Falling back from %s due to %s", model_id, exc)

    @staticmethod
    async def _close_iterator(iterator: AsyncIterator[str]) -> None:
        aclose = getattr(iterator, "aclose", None)
        if callable(aclose):
            with contextlib.suppress(Exception):
                await aclose()

    async def stream_chat(
        self,
        messages: list[ChatMessage],
        system_prompt: str,
        requested_model: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        chain = self.settings.resolve_model_chain(requested_model)
        primary_model = chain[0]
        last_error: Exception | None = None

        for idx, model_id in enumerate(chain):
            emitted_any = False
            started_at = time.monotonic()
            iterator = self._raw_stream(model_id, messages, system_prompt).__aiter__()
            try:
                first_chunk = await self._await_first_chunk(iterator, model_id)
                yield StreamMetaEvent(
                    model_used=model_id,
                    requested_model=requested_model or "auto",
                    fallback_from=primary_model if idx > 0 else None,
                )
                emitted_any = True
                yield StreamTokenEvent(text=first_chunk)

                async for token_event in self._iter_remaining_tokens(
                    iterator, model_id, started_at
                ):
                    yield token_event
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_error = exc
                self._handle_stream_error(model_id, exc, emitted_any)
            finally:
                await self._close_iterator(iterator)

        logger.warning("All fallback LLM models failed; last error: %s", last_error)
        raise LLMUnavailableError(_format_user_friendly_llm_error(last_error))

    async def generate_title(self, user_prompt: str) -> str:
        fallback = fallback_title_from_prompt(user_prompt)
        if not self.settings.GEMINI_API_KEY and self._client is None:
            return fallback

        title_instruction = (
            "Generate a concise 3 to 6 word title for this conversation in the same language "
            "as the user's message. Output ONLY the title text, with no quotes, markdown, or "
            "trailing punctuation."
        )
        messages = [ChatMessage(role="user", content=user_prompt[:1000])]
        chain = self.settings.resolve_model_chain("auto")

        for model_id in chain[:2]:
            try:
                raw_title = await asyncio.wait_for(
                    self._collect_title(model_id, messages, title_instruction),
                    timeout=8.0,
                )
                return _sanitize_generated_title(raw_title, user_prompt)
            except Exception as exc:
                logger.debug("Title generation failed on %s: %s", model_id, exc)
                continue

        return fallback

    async def _collect_title(
        self,
        model_id: str,
        messages: list[ChatMessage],
        title_instruction: str,
    ) -> str:
        collected: list[str] = []
        async for token in self._raw_stream(model_id, messages, title_instruction):
            collected.append(token)
            if sum(len(part) for part in collected) >= 120:
                break
        return "".join(collected)
