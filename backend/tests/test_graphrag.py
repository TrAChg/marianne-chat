from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from app.db.models import Attachment
from app.services.graph_extractor import GraphChunk, extract_graph
from app.services.graph_store import retrieve_graph_rag
from app.services.rag_context import format_rag_context
from app.services.rag_embeddings import EmbeddingService
from app.services.rag_store import index_attachment, retrieve_hybrid
from tests.conftest import FakeChunk, make_test_settings, parse_sse_events


def test_graph_extractor_extracts_entities_relations_and_downweights_toc() -> None:
    toc_chunk = GraphChunk(
        chunk_id="c-toc",
        page_number=1,
        content=(
            "Table des matieres\n"
            "1. Singular Value Decomposition ........ 5\n"
            "2. Principal Component Analysis ........ 12\n"
            "3. Gaussian Mixture Model ........ 24\n"
        ),
    )
    ch1_chunk = GraphChunk(
        chunk_id="c-1",
        page_number=5,
        content=(
            "Singular Value Decomposition (SVD) computes an orthogonal factorization. "
            "SVD uses Matrix Rank Reduction for numerical stability."
        ),
    )
    ch2_chunk = GraphChunk(
        chunk_id="c-2",
        page_number=12,
        content=(
            "Principal Component Analysis (PCA) depends on Singular Value Decomposition "
            "when computing eigenprojections."
        ),
    )
    ch3_chunk = GraphChunk(
        chunk_id="c-3",
        page_number=14,
        content=(
            "Principal Component Analysis (PCA) reduces dimensionality via orthogonal variance."
        ),
    )

    graph = extract_graph([toc_chunk, ch1_chunk, ch2_chunk, ch3_chunk])
    canonical_names = {e.canonical_name for e in graph.entities}

    assert "singular value decomposition" in canonical_names
    assert "principal component analysis" in canonical_names
    assert "svd" in canonical_names
    assert "pca" in canonical_names
    assert any(edge.chunk_id != "c-toc" for edge in graph.edges)
    assert all(edge.chunk_id != "c-toc" for edge in graph.edges)


@pytest.mark.asyncio
async def test_graphrag_two_hop_bridge_retrieves_missed_cross_chapter_chunk(tmp_path: Path) -> None:
    from app.db.database import DatabaseManager

    db_manager = DatabaseManager(f"sqlite+aiosqlite:///{tmp_path / 'bridge.db'}")
    await db_manager.init_db()
    settings = make_test_settings(tmp_path, GEMINI_API_KEY="")
    embed_svc = EmbeddingService(client=None, settings=settings)

    filler_pages = "\n\n".join(
        f"[Page {p}]\nFiller discussion on unrelated topics number {p}."
        for p in range(2, 10)
    )
    doc_text = (
        "[Page 1]\n"
        "Write-Ahead Logging (WAL) ensures durability before data pages are flushed.\n\n"
        f"{filler_pages}\n\n"
        "[Page 10]\n"
        "Checkpoint Coordinator uses Write-Ahead Logging and triggers Buffer Pool Flush.\n\n"
        "[Page 18]\n"
        "Crash Recovery Manager depends on Checkpoint Coordinator to replay committed frames.\n\n"
        "[Page 25]\n"
        "Write-Ahead Logging overview and Crash Recovery Manager summary."
    )

    try:
        async with db_manager.session_factory() as db:
            att = Attachment(
                id="att-bridge",
                client_id="client-a",
                filename="postgres_internals.pdf",
                mime_type="application/pdf",
                size_bytes=len(doc_text),
                storage_path=str(tmp_path / "postgres_internals.pdf"),
                extracted_text=doc_text,
                is_knowledge_base=True,
            )
            db.add(att)
            await index_attachment(db, att, embed_svc, max_chunks=100)
            await db.commit()

            query = "How do Write-Ahead Logging and Crash Recovery Manager interact?"
            rag_sources = await retrieve_hybrid(
                db,
                embed_svc,
                client_id="client-a",
                conversation_id="",
                query=query,
                top_k=2,
            )
            rag_pages = {s.page_number for s in rag_sources}
            assert 10 not in rag_pages

            graph_sources, graph_paths = await retrieve_graph_rag(
                db,
                embed_svc,
                client_id="client-a",
                conversation_id="",
                query=query,
                attachment_ids=["att-bridge"],
                top_k=2,
                max_bridge_chunks=3,
            )
            graph_pages = {s.page_number for s in graph_sources}
            assert 10 in graph_pages or 18 in graph_pages
            assert any(s.retrieval_mode == "graph_bridge" for s in graph_sources)
            assert [s.index for s in graph_sources] == list(range(1, len(graph_sources) + 1))
            assert len(graph_paths) >= 1

            prompt_ctx = format_rag_context(graph_sources, graph_paths)
            assert "<knowledge_graph_paths>" in prompt_ctx
            assert "</knowledge_graph_paths>" in prompt_ctx
    finally:
        await db_manager.dispose()


@pytest.mark.asyncio
async def test_graph_client_isolation_and_knowledge_graph_endpoint(make_client: Any) -> None:
    client, _ = await make_client()
    content = (
        "[Page 1]\n"
        "Gaussian Mixture Model (GMM) uses Expectation Maximization (EM) for clustering. "
        "Gaussian Mixture Model models multimodal distributions.\n\n"
        "[Page 2]\n"
        "Expectation Maximization (EM) optimizes Log-Likelihood Convergence."
    )
    upload_res = await client.post(
        "/api/knowledge/upload",
        headers={"X-Client-ID": "owner-client"},
        files={"file": ("ml_notes.txt", content.encode("utf-8"), "text/plain")},
    )
    assert upload_res.status_code == 201
    doc_id = upload_res.json()["id"]

    owner_graph = await client.get(
        f"/api/knowledge/{doc_id}/graph",
        headers={"X-Client-ID": "owner-client"},
    )
    assert owner_graph.status_code == 200
    body = owner_graph.json()
    assert body["attachment_id"] == doc_id
    assert body["filename"] == "ml_notes.txt"
    assert body["entity_count"] >= 2
    assert body["edge_count"] >= 1
    assert len(body["top_entities"]) >= 2

    other_graph = await client.get(
        f"/api/knowledge/{doc_id}/graph",
        headers={"X-Client-ID": "other-client"},
    )
    assert other_graph.status_code == 404

    del_res = await client.delete(
        f"/api/knowledge/{doc_id}",
        headers={"X-Client-ID": "owner-client"},
    )
    assert del_res.status_code == 204

    after_del = await client.get(
        f"/api/knowledge/{doc_id}/graph",
        headers={"X-Client-ID": "owner-client"},
    )
    assert after_del.status_code == 404


@pytest.mark.asyncio
async def test_graphrag_sse_streaming_persistence_and_retrieval_modes(make_client: Any) -> None:
    async def _stream_handler(
        _model: str, _contents: Any, _config: Any
    ) -> AsyncIterator[FakeChunk]:
        yield FakeChunk(text="Réponse basée sur le graphe [1].")

    client, fake_llm = await make_client(stream_handler=_stream_handler)
    assert fake_llm is not None

    kb_text = (
        "[Page 1]\n"
        "BM25 Lexical Search uses SQLite FTS5 for accent-insensitive matching. "
        "BM25 Lexical Search ranks terms by inverse document frequency.\n\n"
        "[Page 2]\n"
        "Reciprocal Rank Fusion (RRF) combines BM25 Lexical Search and Dense Embeddings."
    )
    up = await client.post(
        "/api/knowledge/upload",
        headers={"X-Client-ID": "graph-stream-client"},
        files={"file": ("rag_arch.md", kb_text.encode("utf-8"), "text/markdown")},
    )
    assert up.status_code == 201

    conv_res = await client.post(
        "/api/conversations",
        headers={"X-Client-ID": "graph-stream-client"},
        json={"title": "Test GraphRAG"},
    )
    assert conv_res.status_code == 201
    conv_id = conv_res.json()["id"]

    stream_res = await client.post(
        f"/api/conversations/{conv_id}/messages/stream",
        headers={"X-Client-ID": "graph-stream-client"},
        json={
            "content": "Comment BM25 Lexical Search et Dense Embeddings sont-ils combinés ?",
            "retrieval_mode": "graphrag",
        },
    )
    assert stream_res.status_code == 200
    events = parse_sse_events(stream_res.text)
    sources_payload = next((payload for name, payload in events if name == "sources"), None)
    assert sources_payload is not None
    assert len(sources_payload["sources"]) >= 1
    assert len(sources_payload["graph_paths"]) >= 1

    conv_detail = await client.get(
        f"/api/conversations/{conv_id}",
        headers={"X-Client-ID": "graph-stream-client"},
    )
    assert conv_detail.status_code == 200
    messages = conv_detail.json()["messages"]
    assistant_msg = next(m for m in messages if m["role"] == "assistant")
    assert len(assistant_msg["sources"]) >= 1
    assert len(assistant_msg["graph_paths"]) >= 1

    off_res = await client.post(
        f"/api/conversations/{conv_id}/messages/{assistant_msg['id']}/regenerate",
        headers={"X-Client-ID": "graph-stream-client"},
        json={"retrieval_mode": "off"},
    )
    assert off_res.status_code == 200
    off_events = parse_sse_events(off_res.text)
    assert all(name != "sources" for name, _ in off_events)
