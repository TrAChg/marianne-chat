from collections.abc import AsyncIterator

from fastapi import Depends, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.rate_limit import RateLimitDecision, SlidingWindowRateLimiter
from app.core.session import resolve_client_id
from app.db.database import DatabaseManager
from app.services.file_processor import FileProcessor
from app.services.llm_client import LLMService


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_db_manager(request: Request) -> DatabaseManager:
    return request.app.state.db_manager


async def get_db(
    db_manager: DatabaseManager = Depends(get_db_manager),
) -> AsyncIterator[AsyncSession]:
    async for session in db_manager.session():
        yield session


def get_file_processor(request: Request) -> FileProcessor:
    return request.app.state.file_processor


def get_llm_service(request: Request) -> LLMService:
    return request.app.state.llm_service


def get_rate_limiter(request: Request) -> SlidingWindowRateLimiter:
    return request.app.state.rate_limiter


def get_client_id(request: Request, response: Response) -> str:
    return resolve_client_id(request, response)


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
