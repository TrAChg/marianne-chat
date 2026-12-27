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
from app.services.rag_context import (
    DETAIL_CONTEXT_BUDGET_CHARS,
    GRAPH_SUPPLEMENT_BUDGET_CHARS,
    MAX_RAG_CONTEXT_CHARS,
    RetrievedSource,
    format_graph_paths,
    format_rag_context,
)
from app.services.rag_embeddings import (
    EMBED_BATCH_SIZE,
    EMBED_MAX_TOKENS_PER_BATCH,
    EmbeddingService,
    build_token_safe_batches,
    estimate_token_count,
)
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
    assert defaults.RAG_TOP_K == 10
    assert DEFAULT_MAX_BRIDGE_CHUNKS == 3
    assert DEFAULT_MAX_GRAPH_PATHS == 16
    assert DETAIL_CONTEXT_BUDGET_CHARS == 24_000
    assert GRAPH_SUPPLEMENT_BUDGET_CHARS == 8_000
    assert MAX_RAG_CONTEXT_CHARS == 32_000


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


@pytest.mark.asyncio
async def test_graphrag_budget_prioritizes_bridge_chunks_and_syncs_prompt_citations(
    tmp_path: Path,
) -> None:
    settings = make_test_settings(tmp_path, GEMINI_API_KEY="")
    db_manager = DatabaseManager(settings.DATABASE_URL)
    embed_svc = EmbeddingService(settings=settings, retry_delay_seconds=0.0)
    await db_manager.init_db()

    filler = " neutral background prose" * 44
    baseline_pages = {3, 8, 13, 18, 20, 21, 22, 28}
    pages: list[str] = []
    for p in range(1, 30):
        marker = f"PAGE_MARKER_{p:02d}"
        if p in baseline_pages:
            body = (
                f"{marker} DurabilityProtocol99 Write-Ahead Logging and Crash Recovery Manager "
                f"coordinate durable commits. Write-Ahead Logging uses Storage Engine {p}. "
                f"Crash Recovery Manager depends on Recovery Log {p}.{filler}"
            )
        elif p == 25:
            body = (
                f"{marker} Checkpoint Coordinator uses Write-Ahead Logging and triggers "
                f"Buffer Pool Flush.{filler}"
            )
        elif p == 26:
            body = (
                f"{marker} Crash Recovery Manager depends on Checkpoint Coordinator to replay "
                f"committed frames from Buffer Pool Flush.{filler}"
            )
        else:
            body = f"{marker} Supplementary chapter discussion on storage internals.{filler}"
        pages.append(f"[Page {p}]\n{body[:1320]}")

    query = (
        "Explain all details about DurabilityProtocol99 Write-Ahead Logging "
        "and Crash Recovery Manager"
    )

    try:
        async with db_manager.session_factory() as session:
            att = Attachment(
                client_id="client-graph-budget-01",
                filename="storage_internals.pdf",
                mime_type="application/pdf",
                size_bytes=sum(len(p) for p in pages),
                storage_path=str(tmp_path / "storage_internals.pdf"),
                extracted_text="\n\n".join(pages),
                is_knowledge_base=True,
            )
            session.add(att)
            await index_attachment(session, att, embed_svc)
            await session.commit()

            expanded_sources, expanded_paths = await retrieve_graph_rag(
                session,
                embed_svc,
                client_id="client-graph-budget-01",
                conversation_id="",
                query=query,
                top_k=8,
                expand_neighbors=True,
            )
            assert len(expanded_paths) >= 4
            assert any(s.retrieval_mode == "graph_bridge" for s in expanded_sources)
            assert any(s.retrieval_mode == "neighbor" for s in expanded_sources)
            assert [s.index for s in expanded_sources] == list(range(1, len(expanded_sources) + 1))

            expanded_prompt = format_rag_context(expanded_sources, expanded_paths)
            graph_block_len = len(format_graph_paths(expanded_paths))
            assert (
                graph_block_len + sum(len(s.content) for s in expanded_sources)
                <= MAX_RAG_CONTEXT_CHARS
            )
            for source in expanded_sources:
                assert f"[{source.index}] Source : storage_internals.pdf" in expanded_prompt
                assert f"PAGE_MARKER_{source.page_number:02d}" in expanded_prompt

            compact_sources, compact_paths = await retrieve_graph_rag(
                session,
                embed_svc,
                client_id="client-graph-budget-01",
                conversation_id="",
                query=query,
                top_k=16,
                expand_neighbors=False,
            )
            compact_prompt = format_rag_context(compact_sources, compact_paths)
            assert (
                len(format_graph_paths(compact_paths))
                + sum(len(s.content) for s in compact_sources)
                <= MAX_RAG_CONTEXT_CHARS
            )
            assert [s.index for s in compact_sources] == list(range(1, len(compact_sources) + 1))
            for source in compact_sources:
                assert f"[{source.index}] Source : storage_internals.pdf" in compact_prompt
                assert f"PAGE_MARKER_{source.page_number:02d}" in compact_prompt
    finally:
        await db_manager.dispose()


def test_token_safe_batches_enforces_count_and_token_limits_for_strings_and_rows() -> None:
    short_texts = [f"chunk-{i}" for i in range(EMBED_BATCH_SIZE + 5)]
    text_batches = build_token_safe_batches(short_texts, str)
    assert [len(b) for b in text_batches] == [EMBED_BATCH_SIZE, 5]
    assert [item for batch in text_batches for item in batch] == short_texts

    long_chunk = "x" * (EMBED_MAX_TOKENS_PER_BATCH * 2)
    rows = [(f"id-{i}", long_chunk) for i in range(3)]
    row_batches = build_token_safe_batches(rows, lambda row: row[1])
    assert [len(b) for b in row_batches] == [1, 1, 1]
    assert all(
        sum(estimate_token_count(content) for _, content in batch) <= EMBED_MAX_TOKENS_PER_BATCH
        for batch in row_batches
    )
    assert [row for batch in row_batches for row in batch] == rows


def test_graph_traversal_connected_subgraph_bonus_requires_branching_hub() -> None:
    entities: dict[str, EntityRef] = {
        f"e{i}": EntityRef(
            id=f"e{i}",
            name=f"Node {i}",
            canonical=f"node {i}",
            attachment_id="att-1",
            chunk_ids=(f"c-{i}",),
            mention_count=5,
        )
        for i in range(5)
    }
    base_edges = [
        EdgeRef(
            id="sem-edge",
            source_id="e0",
            target_id="e1",
            relation="uses",
            weight=3.0,
            attachment_id="att-1",
            chunk_id="c-1",
            page=1,
            excerpt="e0 uses e1",
        ),
        EdgeRef(
            id="co-hop1",
            source_id="e0",
            target_id="e2",
            relation="co_occurs_with",
            weight=10.0,
            attachment_id="att-1",
            chunk_id="c-2",
            page=2,
            excerpt="e0 co-occurs e2",
        ),
        EdgeRef(
            id="co-hop2",
            source_id="e2",
            target_id="e3",
            relation="co_occurs_with",
            weight=10.0,
            attachment_id="att-1",
            chunk_id="c-3",
            page=3,
            excerpt="e2 co-occurs e3",
        ),
    ]

    degree_two_paths = find_graph_paths(
        ["e0"],
        base_edges,
        entities,
        {"att-1": "book.pdf"},
        max_paths=2,
    )
    assert degree_two_paths[0].relation == "uses"

    hub_edges = [
        *base_edges,
        EdgeRef(
            id="co-branch",
            source_id="e2",
            target_id="e4",
            relation="co_occurs_with",
            weight=1.0,
            attachment_id="att-1",
            chunk_id="c-4",
            page=4,
            excerpt="e2 co-occurs e4",
        ),
    ]
    hub_paths = find_graph_paths(
        ["e0"],
        hub_edges,
        entities,
        {"att-1": "book.pdf"},
        max_paths=2,
    )
    assert [(p.source_entity, p.target_entity) for p in hub_paths] == [
        ("Node 0", "Node 2"),
        ("Node 2", "Node 3"),
    ]
