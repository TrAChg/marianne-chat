from pathlib import Path

import pytest

from app.api.routes.chat import _prepare_rag_context, _RagPromptRequest
from app.core.config import Settings
from app.db.database import DatabaseManager
from app.db.models import Attachment
from app.services.query_intent import is_chitchat_or_meta_query, is_global_overview_query
from app.services.rag_embeddings import EmbeddingService
from app.services.rag_indexing import index_attachment


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        GEMINI_API_KEY="",
        DATABASE_URL=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}",
        UPLOAD_DIR=str(tmp_path / "uploads"),
        CORS_ORIGINS="http://localhost:5173",
    )


def test_global_overview_structural_and_typo_queries() -> None:
    assert (
        is_global_overview_query("Ok tell me about architecture gobal in this book pls ?") is True
    )
    assert is_global_overview_query("What is the global architecture of this book?") is True
    assert is_global_overview_query("Describe the structure of this book") is True
    assert is_global_overview_query("Explain the organization of this document") is True
    assert is_global_overview_query("Quelle est l'organisation de ce livre ?") is True
    assert is_global_overview_query("Cấu trúc của cuốn sách này là gì?") is True

    assert is_global_overview_query("Explain program architecture in Chapter 21") is False
    assert is_global_overview_query("What is the structure on p. 581?") is False
    assert is_global_overview_query("Describe the organization of section 4") is False
    assert is_global_overview_query("Explain software architecture") is False
    assert is_global_overview_query("Data structure") is False
    assert is_global_overview_query("Global variables") is False


def test_chitchat_and_ui_meta_queries() -> None:
    chitchat_cases = [
        "ok",
        "Okay!",
        "d'accord",
        "merci",
        "merci beaucoup",
        "thanks",
        "thank you!",
        "cảm ơn",
        "cảm ơn bạn nhiều",
        "hello",
        "hi!",
        "bonjour",
        "salut",
        "xin chào",
        "yes",
        "no",
        "oui",
        "non",
        "got it",
        "understood",
        "ok thanks",
        "yes please",
    ]
    for query in chitchat_cases:
        assert is_chitchat_or_meta_query(query) is True, query

    ui_meta_cases = [
        "can you export pdf",
        "export to pdf",
        "bạn có thể xuất file pdf không",
        "peux-tu exporter en pdf",
        "export conversation as markdown",
        "how to download this chat",
    ]
    for query in ui_meta_cases:
        assert is_chitchat_or_meta_query(query) is True, query

    real_queries = [
        "What is LEGB?",
        "Text and Binary Files",
        "Tell me about Partition floue",
        "Explain Figure 28.1",
        "Summarize this book",
        "Ok tell me about architecture gobal in this book pls ?",
        "Thanks, can you explain Chapter 3?",
        "how does python export pdf",
        "export this chapter to pdf",
        "",
    ]
    for query in real_queries:
        assert is_chitchat_or_meta_query(query) is False, query


@pytest.mark.asyncio
async def test_prepare_rag_context_skips_chitchat_and_retrieves_real_queries(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    db_manager = DatabaseManager(settings.DATABASE_URL)
    await db_manager.init_db()
    embed_svc = EmbeddingService(client=None, settings=settings)

    client_id = "client-intent-test"
    conv_id = "conv-intent-test"
    doc_text = (
        "Chapter 17: Scopes and LEGB.\n"
        "LEGB stands for Local, Enclosing, Global, and Built-in scopes in Python.\n"
        "Name resolution searches these four scopes in order.\n"
    )

    try:
        async with db_manager.session_factory() as db:
            att = Attachment(
                client_id=client_id,
                conversation_id=None,
                is_knowledge_base=True,
                filename="python_scopes.txt",
                mime_type="text/plain",
                size_bytes=len(doc_text.encode()),
                storage_path="python_scopes.txt",
                extracted_text=doc_text,
            )
            db.add(att)
            await db.flush()
            await index_attachment(db, att, embed_svc)
            await db.commit()

        async with db_manager.session_factory() as db:
            prompt_chat, sources_chat, paths_chat = await _prepare_rag_context(
                db,
                embed_svc,
                _RagPromptRequest(
                    client_id=client_id,
                    conversation_id=conv_id,
                    query="merci beaucoup !",
                    base_system_prompt="Base prompt.",
                    retrieval_mode="graphrag",
                    top_k=5,
                ),
            )
            assert prompt_chat == "Base prompt."
            assert sources_chat == []
            assert paths_chat == []

            prompt_meta, sources_meta, paths_meta = await _prepare_rag_context(
                db,
                embed_svc,
                _RagPromptRequest(
                    client_id=client_id,
                    conversation_id=conv_id,
                    query="can you export pdf?",
                    base_system_prompt="Base prompt.",
                    retrieval_mode="graphrag",
                    top_k=5,
                ),
            )
            assert prompt_meta == "Base prompt."
            assert sources_meta == []
            assert paths_meta == []

            prompt_real, sources_real, _ = await _prepare_rag_context(
                db,
                embed_svc,
                _RagPromptRequest(
                    client_id=client_id,
                    conversation_id=conv_id,
                    query="What is LEGB?",
                    base_system_prompt="Base prompt.",
                    retrieval_mode="graphrag",
                    top_k=5,
                ),
            )
            assert "Base prompt." in prompt_real
            assert len(sources_real) >= 1
            assert "LEGB" in prompt_real
    finally:
        await db_manager.dispose()
