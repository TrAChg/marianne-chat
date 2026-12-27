from collections.abc import AsyncIterator
from typing import Any

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from app.db.models import Base

_SQLITE_TABLE_PRAGMAS: dict[str, str] = {
    "attachments": "PRAGMA table_info(attachments)",
    "messages": "PRAGMA table_info(messages)",
}

_SQLITE_COLUMN_MIGRATIONS: tuple[tuple[str, str, str, str | None], ...] = (
    (
        "attachments",
        "is_knowledge_base",
        "ALTER TABLE attachments ADD COLUMN is_knowledge_base BOOLEAN NOT NULL DEFAULT 0",
        "CREATE INDEX IF NOT EXISTS ix_attachments_is_knowledge_base "
        "ON attachments (is_knowledge_base)",
    ),
    (
        "attachments",
        "chunk_count",
        "ALTER TABLE attachments ADD COLUMN chunk_count INTEGER NOT NULL DEFAULT 0",
        None,
    ),
    (
        "attachments",
        "embedding_status",
        "ALTER TABLE attachments ADD COLUMN embedding_status VARCHAR(24) NOT NULL DEFAULT 'none'",
        None,
    ),
    (
        "attachments",
        "outline_json",
        "ALTER TABLE attachments ADD COLUMN outline_json TEXT",
        None,
    ),
    (
        "messages",
        "sources_json",
        "ALTER TABLE messages ADD COLUMN sources_json TEXT",
        None,
    ),
)

_CREATE_FTS5_TABLE_SQL = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS document_chunks_fts USING fts5("
    "chunk_id UNINDEXED, "
    "client_id UNINDEXED, "
    "content, "
    "tokenize='unicode61 remove_diacritics 2'"
    ")"
)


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
        self._is_sqlite = database_url.startswith("sqlite")
        is_file_backed = (
            self._is_sqlite and ":memory:" not in database_url and "mode=memory" not in database_url
        )
        if self._is_sqlite:
            engine_kwargs["connect_args"] = {"check_same_thread": False, "timeout": 5.0}
            if is_file_backed:
                engine_kwargs["poolclass"] = NullPool

        self.engine: AsyncEngine = create_async_engine(
            database_url,
            **engine_kwargs,
        )
        if self._is_sqlite:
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

    async def _run_sqlite_upgrades(self, conn: AsyncConnection) -> None:
        columns_by_table: dict[str, set[str]] = {}
        for table_name, pragma_sql in _SQLITE_TABLE_PRAGMAS.items():
            rows = (await conn.execute(text(pragma_sql))).fetchall()
            columns_by_table[table_name] = {str(row[1]) for row in rows}

        for table_name, column_name, alter_sql, index_sql in _SQLITE_COLUMN_MIGRATIONS:
            if column_name not in columns_by_table.get(table_name, set()):
                await conn.execute(text(alter_sql))
                columns_by_table.setdefault(table_name, set()).add(column_name)
            if index_sql is not None:
                await conn.execute(text(index_sql))

        await conn.execute(text(_CREATE_FTS5_TABLE_SQL))

    async def init_db(self) -> None:
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            if self._is_sqlite:
                await self._run_sqlite_upgrades(conn)

    async def session(self) -> AsyncIterator[AsyncSession]:
        async with self.session_factory() as db_session:
            yield db_session

    async def dispose(self) -> None:
        await self.engine.dispose()
