import asyncio
import logging
import math
import operator
import sys
from array import array
from collections.abc import Sequence
from typing import Any

from google import genai
from google.genai import types

from app.core.config import Settings

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 32
DEFAULT_EMBED_TIMEOUT_SECONDS = 20.0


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
    ) -> None:
        self.settings = settings
        self._client = client
        self.timeout_seconds = timeout_seconds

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

    async def embed_documents(self, texts: list[str]) -> list[bytes] | None:
        if not texts:
            return []
        client = self._get_client()
        if client is None:
            return None

        packed_all: list[bytes] = []
        try:
            for start in range(0, len(texts), EMBED_BATCH_SIZE):
                batch = texts[start : start + EMBED_BATCH_SIZE]
                batch_vectors = await self._embed_batch(client, batch, "RETRIEVAL_DOCUMENT")
                if batch_vectors is None:
                    return None
                packed_all.extend(batch_vectors)
            return packed_all
        except Exception as exc:
            logger.warning("Document embedding failed; falling back to BM25: %s", exc)
            return None

    async def embed_query(self, query: str) -> bytes | None:
        cleaned = query.strip()
        if not cleaned:
            return None
        client = self._get_client()
        if client is None:
            return None

        try:
            vectors = await self._embed_batch(client, [cleaned], "RETRIEVAL_QUERY")
            return vectors[0] if vectors else None
        except Exception as exc:
            logger.warning("Query embedding failed; falling back to BM25: %s", exc)
            return None
