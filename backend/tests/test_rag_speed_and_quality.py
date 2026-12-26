import asyncio
import time
from pathlib import Path
from typing import Any

import pytest
from google.genai import errors as genai_errors
from sqlalchemy import select

from app.core.config import Settings
from app.db.database import DatabaseManager
from app.db.models import Attachment, DocumentChunk
from app.services.file_processor import MAX_EXTRACTED_TEXT_CHARS
from app.services.graph_candidates import find_candidates
from app.services.graph_store import (
    DEFAULT_MAX_BRIDGE_CHUNKS,
    DEFAULT_MAX_GRAPH_PATHS,
    retrieve_graph_rag,
)
from app.services.graph_traversal import EdgeRef, EntityRef, find_graph_paths
from app.services.llm_client import _format_user_friendly_llm_error
from app.services.rag_chunker import DEFAULT_MAX_CHUNKS
from app.services.rag_context import MAX_RAG_CONTEXT_CHARS, RetrievedSource, format_rag_context
from app.services.rag_embeddings import EmbeddingService
from app.services.rag_store import (
    backfill_attachment_embeddings,
    expand_neighbor_chunks,
    index_attachment,
    retrieve_hybrid,
)
from tests.conftest import (
    FakeChunk,
    FakeEmbedClient,
    FakeEmbeddingValue,
    FakeEmbedResponse,
    make_test_settings,
    parse_sse_events,
)


def test_expanded_document_capacity_and_rag_defaults() -> None:
    defaults = Settings(_env_file=None)  # type: ignore[call-arg]
    assert MAX_EXTRACTED_TEXT_CHARS == 5_000_000
    assert DEFAULT_MAX_CHUNKS == 4000
    assert defaults.RAG_MAX_CHUNKS_PER_DOC == 4000
    assert defaults.RAG_TOP_K == 8
    assert DEFAULT_MAX_BRIDGE_CHUNKS == 5
    assert DEFAULT_MAX_GRAPH_PATHS == 16
    assert MAX_RAG_CONTEXT_CHARS == 22_000


@pytest.mark.asyncio
async def test_neighbor_window_expansion_retrieves_contiguous_section_within_budget(
    tmp_path: Path,
) -> None:
    settings = make_test_settings(tmp_path, GEMINI_API_KEY="")
    db_manager = DatabaseManager(settings.DATABASE_URL)
    embed_svc = EmbeddingService(settings=settings, retry_delay_seconds=0.0)
    await db_manager.init_db()

    pages = [
        "[Page 1]\nIntroduction generale au livre Python.",
        "[Page 2]\nChapitre 14 Partie 1 : Debut de la section Iterators et protocole __iter__.",
        "[Page 3]\nChapitre 14 Partie 2 : Suite sur les generateurs et yield.",
        "[Page 4]\nChapitre 14 Partie 3 : AnchorUniqueSectionToken777 details du mecanisme.",
        "[Page 5]\nChapitre 14 Partie 4 : Exemple avance de comprehension et map.",
        "[Page 6]\nChapitre 14 Partie 5 : Conclusion de la section sur les performances.",
        "[Page 7]\nChapitre 15 : Autre sujet completement independant.",
    ]

    try:
        async with db_manager.session_factory() as session:
            att = Attachment(
                client_id="client-neighbor-01",
                filename="learning_python.pdf",
                mime_type="application/pdf",
                size_bytes=4096,
                storage_path=str(tmp_path / "learning_python.pdf"),
                extracted_text="\n\n".join(pages),
                is_knowledge_base=True,
            )
            session.add(att)
            await index_attachment(session, att, embed_svc)
            await session.commit()

            # Default query -> +-1 neighbor window around Page 4 (Pages 3, 4, 5)
            narrow = await retrieve_hybrid(
                session,
                embed_svc,
                client_id="client-neighbor-01",
                conversation_id="conv-n1",
                query="AnchorUniqueSectionToken777",
                top_k=3,
                expand_neighbors=True,
            )
            assert [s.page_number for s in narrow] == [3, 4, 5]
            assert any(s.retrieval_mode == "neighbor" for s in narrow)

            # Comprehensive query -> +-2 neighbor window around Page 4 (Pages 2, 3, 4, 5, 6)
            wide = await retrieve_hybrid(
                session,
                embed_svc,
                client_id="client-neighbor-01",
                conversation_id="conv-n1",
                query="Explain all details of AnchorUniqueSectionToken777",
                top_k=3,
                expand_neighbors=True,
            )
            assert [s.page_number for s in wide] == [2, 3, 4, 5, 6]
            assert [s.index for s in wide] == [1, 2, 3, 4, 5]

            # Context budget enforcement keeps total content <= MAX_RAG_CONTEXT_CHARS
            huge_sources = [
                RetrievedSource(
                    index=i + 1,
                    chunk_id=f"c-{i}",
                    attachment_id="att-budget",
                    filename="huge.pdf",
                    page_number=i + 1,
                    excerpt="x" * 100,
                    score=1.0 / (i + 1),
                    retrieval_mode="bm25",
                    content="A" * 5000,
                    chunk_index=i,
                )
                for i in range(10)
            ]
            budgeted = await expand_neighbor_chunks(
                session,
                "client-neighbor-01",
                huge_sources,
                window=0,
                max_context_chars=MAX_RAG_CONTEXT_CHARS,
            )
            assert sum(len(s.content) for s in budgeted) <= MAX_RAG_CONTEXT_CHARS
            formatted = format_rag_context(huge_sources)
            assert len(formatted) <= MAX_RAG_CONTEXT_CHARS + 1200
    finally:
        await db_manager.dispose()


def test_user_friendly_llm_error_formatting_never_leaks_raw_api_payload() -> None:
    token_overflow_exc = genai_errors.APIError(
        429,
        {
            "error": {
                "code": 429,
                "message": (
                    "Quota exceeded for metric: generativelanguage.googleapis.com/"
                    "GenerateContentInputTokens, limit: 16000, input_token_count: 54000. "
                    "Please retry in 8s."
                ),
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "8s"}
                ],
            }
        },
    )
    msg_tokens = _format_user_friendly_llm_error(token_overflow_exc)
    assert "RAG" in msg_tokens
    assert "8s" in msg_tokens
    assert "RESOURCE_EXHAUSTED" not in msg_tokens
    assert "googleapis.com" not in msg_tokens
    assert "{" not in msg_tokens

    generic_429 = genai_errors.APIError(
        429,
        {
            "error": {
                "code": 429,
                "message": "Too many requests",
                "status": "RESOURCE_EXHAUSTED",
                "details": [{"retryDelay": "12s"}],
            }
        },
    )
    msg_429 = _format_user_friendly_llm_error(generic_429)
    assert "12s" in msg_429
    assert "saturés" in msg_429
    assert "RESOURCE_EXHAUSTED" not in msg_429
    assert "{" not in msg_429

    err_503 = genai_errors.APIError(503, {"error": {"message": "Backend overloaded"}})
    msg_503 = _format_user_friendly_llm_error(err_503)
    assert "temporairement indisponible" in msg_503
    assert "Backend overloaded" not in msg_503

    msg_timeout = _format_user_friendly_llm_error(TimeoutError("timed out"))
    assert "temporairement indisponible" in msg_timeout


@pytest.mark.asyncio
async def test_sse_error_event_emits_clean_message_without_raw_dict(make_client) -> None:
    async def failing_handler(_model: str, _contents: Any, _config: Any):
        raise genai_errors.APIError(
            429,
            {
                "error": {
                    "code": 429,
                    "message": "limit: 16000 GenerateContentInputTokens exceeded",
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [{"retryDelay": "9s"}],
                }
            },
        )
        yield FakeChunk("unreachable")

    client, _ = await make_client(stream_handler=failing_handler)
    headers = {"X-Client-ID": "visitor-clean-err-01"}

    async with client:
        conv_id = (await client.post("/api/conversations", headers=headers)).json()["id"]
        res = await client.post(
            f"/api/conversations/{conv_id}/messages/stream",
            json={"content": "Analyse tout le livre"},
            headers=headers,
        )
        assert res.status_code == 200
        events = parse_sse_events(res.text)
        err_name, err_payload = events[-1]
        assert err_name == "error"
        assert "9s" in err_payload["message"]
        assert "RAG" in err_payload["message"]
        assert "RESOURCE_EXHAUSTED" not in err_payload["message"]
        assert "{" not in err_payload["message"]


def test_graph_candidates_filters_editorial_phrases_and_tutorial_dummy_acronyms() -> None:
    content = (
        "More Details on Python Iterators. See Python Reference for background. "
        "For More Information check Next Chapter Overview and Previous Chapter Recap. "
        "Test Your Knowledge in Chapter Summary Notes. Voir Annexe Technique et "
        "Plus de details sur Python. "
        "Example variables SPAM, EGGS, FOO, BAR, BAZ, QUX, ABC, XYZ are placeholders, "
        "whereas Garbage Collector and Bytecode Compiler use AST and GIL."
    )
    candidates = find_candidates(content)
    for noise in (
        "more details",
        "see python",
        "see python reference",
        "for more information",
        "next chapter overview",
        "previous chapter recap",
        "test your knowledge",
        "chapter summary notes",
        "voir annexe technique",
        "plus de details",
        "spam",
        "eggs",
        "foo",
        "bar",
        "baz",
        "qux",
        "abc",
        "xyz",
    ):
        assert noise not in candidates
    assert "garbage collector" in candidates
    assert "bytecode compiler" in candidates
    assert "ast" in candidates
    assert "gil" in candidates


def test_graph_traversal_returns_up_to_16_paths_and_prioritizes_typed_relations() -> None:
    entities: dict[str, EntityRef] = {
        f"e{i}": EntityRef(
            id=f"e{i}",
            name=f"Concept {i}",
            canonical=f"concept {i}",
            attachment_id="att-1",
            chunk_ids=(f"c-{i}",),
            mention_count=10,
        )
        for i in range(25)
    }
    edges: list[EdgeRef] = []
    # Seed e0 has 10 typed semantic edges and 10 higher-raw-weight co_occurs_with edges
    for i in range(1, 11):
        edges.append(
            EdgeRef(
                id=f"sem-{i}",
                source_id="e0",
                target_id=f"e{i}",
                relation="uses",
                weight=3.0,
                attachment_id="att-1",
                chunk_id=f"c-{i}",
                page=i,
                excerpt=f"e0 uses e{i}",
            )
        )
        edges.append(
            EdgeRef(
                id=f"hop2-{i}",
                source_id=f"e{i}",
                target_id=f"e{i + 10}",
                relation="depends_on",
                weight=3.0,
                attachment_id="att-1",
                chunk_id=f"c-{i + 10}",
                page=i + 10,
                excerpt=f"e{i} depends_on e{i + 10}",
            )
        )
    edges.append(
        EdgeRef(
            id="co-noise",
            source_id="e0",
            target_id="e24",
            relation="co_occurs_with",
            weight=10.0,
            attachment_id="att-1",
            chunk_id="c-24",
            page=24,
            excerpt="co-occurs",
        )
    )

    paths = find_graph_paths(
        ["e0", "e1", "e2", "e3"],
        edges,
        entities,
        {"att-1": "book.pdf"},
        max_paths=DEFAULT_MAX_GRAPH_PATHS,
    )
    assert len(paths) == 16
    assert all(p.relation in {"uses", "depends_on"} for p in paths)


@pytest.mark.asyncio
async def test_non_blocking_upload_returns_indexing_immediately_and_backfills_async(
    make_client,
) -> None:
    gate = asyncio.Event()
    started = asyncio.Event()

    class SlowAsyncEmbedModels:
        async def embed_content(
            self,
            *,
            model: str,
            contents: list[str],
            config: Any = None,
        ) -> FakeEmbedResponse:
            started.set()
            await gate.wait()
            return FakeEmbedResponse([FakeEmbeddingValue([1.0, 0.0, 0.0, 0.0]) for _ in contents])

    slow_client = type(
        "SlowEmbedClient",
        (),
        {"aio": type("AIO", (), {"models": SlowAsyncEmbedModels()})()},
    )()

    settings_override = {"EMBEDDING_DIM": 4}
    client, _ = await make_client(settings_overrides=settings_override)
    app = client._transport.app
    app.state.embedding_service = EmbeddingService(
        settings=app.state.settings,
        client=slow_client,
        retry_delay_seconds=0.0,
    )
    headers = {"X-Client-ID": "visitor-async-upload-01"}

    async with client:
        t0 = time.monotonic()
        res = await client.post(
            "/api/knowledge/upload",
            files={
                "file": (
                    "learning_python.md",
                    (
                        b"[Page 1]\nPython Iterators use __iter__ and __next__.\n\n"
                        b"[Page 2]\nGenerators depend on Python Iterators via yield."
                    ),
                    "text/markdown",
                )
            },
            headers=headers,
        )
        elapsed = time.monotonic() - t0
        assert res.status_code == 201
        assert elapsed < 2.0
        body = res.json()
        assert body["embedding_status"] == "indexing"
        assert body["chunk_count"] == 2
        doc_id = body["id"]

        # Immediately searchable via BM25 + GraphRAG while embeddings are still blocked on gate!
        async with app.state.db_manager.session_factory() as session:
            sources, paths = await retrieve_graph_rag(
                session,
                app.state.embedding_service,
                client_id="visitor-async-upload-01",
                conversation_id="",
                query="Python Iterators",
                top_k=4,
            )
            assert len(sources) >= 1
            assert sources[0].retrieval_mode == "bm25"

        # Release the gate and wait for background backfill to finish.
        await asyncio.wait_for(started.wait(), timeout=2.0)
        gate.set()
        pending = list(app.state.background_tasks)
        if pending:
            await asyncio.wait_for(asyncio.gather(*pending), timeout=3.0)

        listed = (await client.get("/api/knowledge", headers=headers)).json()
        assert listed[0]["id"] == doc_id
        assert listed[0]["embedding_status"] == "indexed"

        async with app.state.db_manager.session_factory() as session:
            chunks = (
                (
                    await session.execute(
                        select(DocumentChunk).where(DocumentChunk.attachment_id == doc_id)
                    )
                )
                .scalars()
                .all()
            )
            assert len(chunks) == 2
            assert all(c.embedding is not None for c in chunks)


@pytest.mark.asyncio
async def test_backfill_handles_partial_failure_and_mid_backfill_deletion(tmp_path: Path) -> None:
    settings = make_test_settings(tmp_path, EMBEDDING_DIM=4)
    db_manager = DatabaseManager(settings.DATABASE_URL)
    await db_manager.init_db()

    batch_calls = 0

    def partial_embed(_m: str, contents: list[str], _cfg: Any) -> list[list[float]]:
        nonlocal batch_calls
        batch_calls += 1
        if batch_calls == 1:
            return [[1.0, 0.0, 0.0, 0.0] for _ in contents]
        raise genai_errors.APIError(429, {"error": {"message": "Quota exceeded"}})

    embed_svc = EmbeddingService(
        settings=settings,
        client=FakeEmbedClient(partial_embed),
        retry_delay_seconds=0.0,
    )
    doc_text = "\n\n".join(f"[Page {i}]\nSection {i} about Python." for i in range(1, 29))

    try:
        async with db_manager.session_factory() as session:
            att = Attachment(
                client_id="client-bf-01",
                filename="partial.md",
                mime_type="text/markdown",
                size_bytes=len(doc_text),
                storage_path=str(tmp_path / "partial.md"),
                extracted_text=doc_text,
                is_knowledge_base=True,
            )
            session.add(att)
            await index_attachment(session, att, embed_svc, run_embeddings=False)
            await session.commit()
            assert att.embedding_status == "indexing"
            att_id = att.id

        await backfill_attachment_embeddings(db_manager, att_id, embed_svc)

        async with db_manager.session_factory() as session:
            refreshed = await session.get(Attachment, att_id)
            assert refreshed is not None
            assert refreshed.embedding_status == "partial"

        # Graceful exit if attachment does not exist / was deleted before backfill
        await backfill_attachment_embeddings(db_manager, "nonexistent-attachment-id", embed_svc)
    finally:
        await db_manager.dispose()
