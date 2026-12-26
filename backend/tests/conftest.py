import asyncio
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.core.config import Settings
from app.core.rate_limit import SlidingWindowRateLimiter
from app.main import create_app
from app.services.llm_client import LLMService
from app.services.rag_embeddings import EmbeddingService


class FakeChunk:
    def __init__(self, text: str) -> None:
        self.text = text


class FakeEmbeddingValue:
    def __init__(self, values: list[float]) -> None:
        self.values = values


class FakeEmbedResponse:
    def __init__(self, embeddings: list[FakeEmbeddingValue]) -> None:
        self.embeddings = embeddings


class FakeAsyncEmbedModels:
    def __init__(
        self,
        handler: Callable[[str, list[str], Any], list[list[float]]],
    ) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def embed_content(
        self,
        *,
        model: str,
        contents: list[str],
        config: Any = None,
    ) -> FakeEmbedResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        vectors = self._handler(model, contents, config)
        return FakeEmbedResponse([FakeEmbeddingValue(vec) for vec in vectors])


class FakeEmbedClient:
    def __init__(
        self,
        handler: Callable[[str, list[str], Any], list[list[float]]],
    ) -> None:
        self.models_api = FakeAsyncEmbedModels(handler)
        self.aio = type("FakeAIO", (), {"models": self.models_api})()


class FakeAsyncModels:
    def __init__(
        self,
        handler: Callable[[str, Any, Any], AsyncIterator[FakeChunk]],
    ) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def generate_content_stream(
        self,
        *,
        model: str,
        contents: Any,
        config: Any = None,
    ) -> AsyncIterator[FakeChunk]:
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._handler(model, contents, config)


class FakeGenAIClient:
    def __init__(
        self,
        handler: Callable[[str, Any, Any], AsyncIterator[FakeChunk]],
    ) -> None:
        self.models_api = FakeAsyncModels(handler)
        self.aio = type("FakeAIO", (), {"models": self.models_api})()


def parse_sse_events(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    current_event = "message"
    data_lines: list[str] = []

    for line in raw_body.splitlines():
        if line == "":
            if data_lines:
                payload = json.loads("\n".join(data_lines))
                events.append((current_event, payload))
                current_event = "message"
                data_lines = []
        elif line.startswith("event:"):
            current_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())

    if data_lines:
        events.append((current_event, json.loads("\n".join(data_lines))))
    return events


def make_test_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "GEMINI_API_KEY": "test-fake-key",
        "DATABASE_URL": f"sqlite+aiosqlite:///{tmp_path / 'test.db'}",
        "UPLOAD_DIR": str(tmp_path / "uploads"),
        "RATE_LIMIT_PER_MINUTE": 15,
        "RATE_LIMIT_PER_DAY": 100,
        "MAX_UPLOAD_MB": 2,
        "LLM_FIRST_TOKEN_TIMEOUT_SECONDS": 2.0,
        "LLM_REQUEST_TIMEOUT_SECONDS": 5.0,
    }
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.fixture
async def make_client(tmp_path: Path):
    created_apps: list[Any] = []

    async def _factory(
        *,
        stream_handler: Callable[[str, Any, Any], AsyncIterator[FakeChunk]] | None = None,
        embed_handler: Callable[[str, list[str], Any], list[list[float]]] | None = None,
        embedding_service: EmbeddingService | None = None,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        settings_overrides: dict[str, Any] | None = None,
    ) -> tuple[httpx.AsyncClient, FakeGenAIClient | None]:
        settings = make_test_settings(tmp_path, **(settings_overrides or {}))
        fake_client = FakeGenAIClient(stream_handler) if stream_handler else None
        llm_service = LLMService(settings=settings, client=fake_client)
        if embedding_service is not None:
            resolved_embeddings = embedding_service
        elif embed_handler is not None:
            resolved_embeddings = EmbeddingService(
                settings=settings,
                client=FakeEmbedClient(embed_handler),
            )
        else:
            offline_settings = settings.model_copy(update={"GEMINI_API_KEY": ""})
            resolved_embeddings = EmbeddingService(settings=offline_settings)
        app = create_app(
            settings=settings,
            llm_service=llm_service,
            embedding_service=resolved_embeddings,
            rate_limiter=rate_limiter,
        )
        await app.state.db_manager.init_db()
        created_apps.append(app)
        transport = httpx.ASGITransport(app=app)
        client = httpx.AsyncClient(transport=transport, base_url="http://testserver")
        return client, fake_client

    yield _factory

    for app in created_apps:
        pending = list(getattr(app.state, "background_tasks", ()))
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await app.state.db_manager.dispose()
