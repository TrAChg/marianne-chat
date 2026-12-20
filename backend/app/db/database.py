from collections.abc import AsyncIterator
from typing import Any

from sqlalchemy import event
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from app.db.models import Base


def _configure_sqlite_connection(is_file_backed: bool) -> Any:
    def _on_connect(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=5000")
            if is_file_backed:
                cursor.execute("PRAGMA journal_mode=WAL")
        finally:
            cursor.close()

    return _on_connect


class DatabaseManager:
    def __init__(self, database_url: str) -> None:
        engine_kwargs: dict[str, Any] = {"future": True}
        is_sqlite = database_url.startswith("sqlite")
        is_file_backed = (
            is_sqlite
            and ":memory:" not in database_url
            and "mode=memory" not in database_url
        )
        if is_sqlite:
            engine_kwargs["connect_args"] = {"check_same_thread": False, "timeout": 5.0}
            if is_file_backed:
                engine_kwargs["poolclass"] = NullPool

        self.engine: AsyncEngine = create_async_engine(
            database_url,
            **engine_kwargs,
        )
        if is_sqlite:
            event.listen(
                self.engine.sync_engine,
                "connect",
                _configure_sqlite_connection(is_file_backed),
            )

        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )

    async def init_db(self) -> None:
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def session(self) -> AsyncIterator[AsyncSession]:
        async with self.session_factory() as db_session:
            yield db_session

    async def dispose(self) -> None:
        await self.engine.dispose()
