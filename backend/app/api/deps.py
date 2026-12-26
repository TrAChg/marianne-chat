import asyncio
from collections.abc import AsyncIterator, Coroutine
from typing import Any, cast

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.rate_limit import RateLimitDecision, SlidingWindowRateLimiter
from app.db.database import DatabaseManager
from app.services.file_processor import FileProcessor
from app.services.llm_client import LLMService
from app.services.rag_embeddings import EmbeddingService


def get_settings_dep(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


def get_db_manager(request: Request) -> DatabaseManager:
    return cast(DatabaseManager, request.app.state.db_manager)


async def get_db(
    db_manager: DatabaseManager = Depends(get_db_manager),
) -> AsyncIterator[AsyncSession]:
    async for session in db_manager.session():
        yield session


def get_file_processor(request: Request) -> FileProcessor:
    return cast(FileProcessor, request.app.state.file_processor)


def get_llm_service(request: Request) -> LLMService:
    return cast(LLMService, request.app.state.llm_service)


def get_embedding_service(request: Request) -> EmbeddingService:
    return cast(EmbeddingService, request.app.state.embedding_service)


def get_rate_limiter(request: Request) -> SlidingWindowRateLimiter:
    return cast(SlidingWindowRateLimiter, request.app.state.rate_limiter)


def schedule_background_task(
    request: Request,
    coro: Coroutine[Any, Any, Any],
) -> asyncio.Task[Any]:
    tasks = cast(set[asyncio.Task[Any]], request.app.state.background_tasks)
    task = asyncio.create_task(coro)
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return task


def enforce_rate_limit(
    request: Request,
    rate_limiter: SlidingWindowRateLimiter = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings_dep),
) -> RateLimitDecision:
    return rate_limiter.enforce(
        request,
        trust_proxy_headers=settings.TRUST_PROXY_HEADERS,
        trusted_proxy_hops=settings.TRUSTED_PROXY_HOPS,
    )
