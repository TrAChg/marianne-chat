import asyncio
import logging
import math
import operator
import sys
from array import array
from collections.abc import Callable, Sequence
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.core.config import Settings

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 24
EMBED_MAX_TOKENS_PER_BATCH = 12_000
DEFAULT_EMBED_TIMEOUT_SECONDS = 20.0
DEFAULT_RETRY_DELAY_SECONDS = 2.0


def estimate_token_count(text: str) -> int:
    return max(1, len(text) // 3)


def build_token_safe_batches[T](
    items: Sequence[T],
    text_of: Callable[[T], str],
) -> list[list[T]]:
    batches: list[list[T]] = []
    current_batch: list[T] = []
    current_tokens = 0

    for item in items:
        item_tokens = estimate_token_count(text_of(item))
        if current_batch and (
            len(current_batch) >= EMBED_BATCH_SIZE
            or current_tokens + item_tokens > EMBED_MAX_TOKENS_PER_BATCH
        ):
            batches.append(current_batch)
            current_batch = []
            current_tokens = 0
        current_batch.append(item)
        current_tokens += item_tokens

    if current_batch:
        batches.append(current_batch)
    return batches


def _is_transient_embed_error(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in (429, 503)
    return False


def normalize_and_pack(values: Sequence[float]) -> bytes | None:
    if not values:
        return None
    norm = math.sqrt(sum(v * v for v in values))
    if norm <= 0.0 or not math.isfinite(norm):
        return None
    normalized = array("f", (v / norm for v in values))
    if sys.byteorder != "little":
        normalized.byteswap()
    return normalized.tobytes()


def unpack_embedding(blob: bytes) -> array:
    vec = array("f")
    vec.frombytes(blob)
    if sys.byteorder != "little":
        vec.byteswap()
    return vec


def cosine_similarity_packed(query_vec: array, chunk_blob: bytes) -> float:
    if not chunk_blob or len(chunk_blob) % 4 != 0:
        return 0.0
    chunk_vec = unpack_embedding(chunk_blob)
    if len(chunk_vec) != len(query_vec):
        return 0.0
    return float(sum(map(operator.mul, query_vec, chunk_vec)))


class EmbeddingService:
    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        *,
        timeout_seconds: float = DEFAULT_EMBED_TIMEOUT_SECONDS,
        retry_delay_seconds: float = DEFAULT_RETRY_DELAY_SECONDS,
    ) -> None:
        self.settings = settings
        self._client = client
        self.timeout_seconds = timeout_seconds
        self.retry_delay_seconds = max(0.0, retry_delay_seconds)

    @property
    def is_configured(self) -> bool:
        return self._client is not None or bool(self.settings.GEMINI_API_KEY)

    def _get_client(self) -> Any | None:
        if self._client is not None:
            return self._client
        if not self.settings.GEMINI_API_KEY:
            return None
        self._client = genai.Client(api_key=self.settings.GEMINI_API_KEY)
        return self._client

    async def _embed_batch(
        self,
        client: Any,
        texts: list[str],
        task_type: str,
    ) -> list[bytes] | None:
        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self.settings.EMBEDDING_DIM,
        )
        response = await asyncio.wait_for(
            client.aio.models.embed_content(
                model=self.settings.EMBEDDING_MODEL,
                contents=texts,
                config=config,
            ),
            timeout=self.timeout_seconds,
        )
        embeddings = getattr(response, "embeddings", None)
        if not embeddings or len(embeddings) != len(texts):
            logger.warning(
                "Embedding API returned %s vectors for %d inputs; falling back to BM25",
                0 if not embeddings else len(embeddings),
                len(texts),
            )
            return None

        packed: list[bytes] = []
        for emb in embeddings:
            values = getattr(emb, "values", None)
            blob = normalize_and_pack(values) if values else None
            if blob is None:
                return None
            packed.append(blob)
        return packed

    async def _embed_batch_with_retry(
        self,
        client: Any,
        texts: list[str],
        task_type: str,
    ) -> list[bytes] | None:
        for attempt in range(2):
            try:
                return await self._embed_batch(client, texts, task_type)
            except Exception as exc:
                if attempt == 0 and _is_transient_embed_error(exc):
                    logger.warning("Transient embedding error; retrying batch once: %s", exc)
                    if self.retry_delay_seconds > 0:
                        await asyncio.sleep(self.retry_delay_seconds)
                    continue
                logger.warning("Embedding batch failed: %s", exc)
                return None
        return None

    async def embed_document_batch(self, texts: list[str]) -> list[bytes] | None:
        if not texts:
            return []
        client = self._get_client()
        if client is None:
            return None
        return await self._embed_batch_with_retry(client, texts, "RETRIEVAL_DOCUMENT")

    async def embed_documents(self, texts: list[str]) -> list[bytes | None] | None:
        if not texts:
            return []
        client = self._get_client()
        if client is None:
            return None

        packed_all: list[bytes | None] = []
        batches = build_token_safe_batches(texts, str)
        for batch in batches:
            batch_vectors = await self._embed_batch_with_retry(client, batch, "RETRIEVAL_DOCUMENT")
            if batch_vectors is None:
                if not packed_all:
                    logger.warning("Document embedding failed on first batch; falling back to BM25")
                    return None
                remaining = len(texts) - len(packed_all)
                logger.warning(
                    "Document embedding stopped mid-document; preserving %d vectors (%d BM25-only)",
                    len(packed_all),
                    remaining,
                )
                packed_all.extend([None] * remaining)
                return packed_all
            packed_all.extend(batch_vectors)
        return packed_all

    async def embed_query(self, query: str) -> bytes | None:
        cleaned = query.strip()
        if not cleaned:
            return None
        client = self._get_client()
        if client is None:
            return None

        vectors = await self._embed_batch_with_retry(client, [cleaned], "RETRIEVAL_QUERY")
        return vectors[0] if vectors else None
