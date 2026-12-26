import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.routes import chat, conversations, files, knowledge, meta
from app.core.config import Settings, get_settings
from app.core.rate_limit import SlidingWindowRateLimiter
from app.db.database import DatabaseManager
from app.services.file_processor import FileProcessor
from app.services.llm_client import LLMService
from app.services.rag_embeddings import EmbeddingService

SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "strict-origin-when-cross-origin"),
    ("X-Frame-Options", "DENY"),
    ("Permissions-Policy", "camera=(), microphone=(), geolocation=()"),
)


class SecurityHeadersMiddleware:
    """Pure ASGI middleware to attach security headers without buffering SSE streams."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS:
                    headers.setdefault(name, value)
            await send(message)

        await self.app(scope, receive, send_with_security_headers)


def create_app(
    *,
    settings: Settings | None = None,
    llm_service: LLMService | None = None,
    embedding_service: EmbeddingService | None = None,
    rate_limiter: SlidingWindowRateLimiter | None = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    db_manager = DatabaseManager(app_settings.DATABASE_URL)
    file_processor = FileProcessor(
        upload_dir=app_settings.UPLOAD_DIR,
        max_upload_bytes=app_settings.max_upload_bytes,
    )
    limiter = rate_limiter or SlidingWindowRateLimiter(
        per_minute=app_settings.RATE_LIMIT_PER_MINUTE,
        per_day=app_settings.RATE_LIMIT_PER_DAY,
    )
    llm = llm_service or LLMService(settings=app_settings)
    embeddings = embedding_service or EmbeddingService(settings=app_settings)

    background_tasks: set[asyncio.Task[Any]] = set()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await db_manager.init_db()
        try:
            yield
        finally:
            pending = list(background_tasks)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            await db_manager.dispose()

    application = FastAPI(
        title="Marianne Chat API",
        version="0.1.0",
        lifespan=lifespan,
    )

    application.state.settings = app_settings
    application.state.db_manager = db_manager
    application.state.file_processor = file_processor
    application.state.rate_limiter = limiter
    application.state.llm_service = llm
    application.state.embedding_service = embeddings
    application.state.background_tasks = background_tasks

    application.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Retry-After"],
    )
    application.add_middleware(SecurityHeadersMiddleware)

    application.include_router(meta.router)
    application.include_router(files.router)
    application.include_router(knowledge.router)
    application.include_router(conversations.router)
    application.include_router(chat.router)

    return application


app = create_app()
