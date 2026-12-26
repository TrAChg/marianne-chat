from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from app.db.models import Attachment
from app.services.graph_candidates import find_candidates
from app.services.graph_extractor import GraphChunk, extract_graph
from app.services.graph_paths import GraphPath
from app.services.graph_store import retrieve_graph_rag
from app.services.graph_traversal import EntityRef, find_seed_entities
from app.services.rag_context import RetrievedSource, format_rag_context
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
        f"[Page {p}]\nFiller discussion on unrelated topics number {p}." for p in range(2, 10)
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
async def test_graph_client_isolation_and_deletion_cleanup(make_client: Any) -> None:
    async def _stream_handler(
        _model: str, _contents: Any, _config: Any
    ) -> AsyncIterator[FakeChunk]:
        yield FakeChunk(text="Réponse test [1].")

    client, _ = await make_client(stream_handler=_stream_handler)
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

    owner_conv = (
        await client.post(
            "/api/conversations",
            headers={"X-Client-ID": "owner-client"},
            json={"title": "Owner"},
        )
    ).json()["id"]
    other_conv = (
        await client.post(
            "/api/conversations",
            headers={"X-Client-ID": "other-client"},
            json={"title": "Other"},
        )
    ).json()["id"]

    query_payload = {
        "content": "How does Gaussian Mixture Model relate to Expectation Maximization?",
        "retrieval_mode": "graphrag",
    }
    owner_events = parse_sse_events(
        (
            await client.post(
                f"/api/conversations/{owner_conv}/messages/stream",
                headers={"X-Client-ID": "owner-client"},
                json=query_payload,
            )
        ).text
    )
    owner_sources = next((p for name, p in owner_events if name == "sources"), None)
    assert owner_sources is not None
    assert len(owner_sources["graph_paths"]) >= 1

    other_events = parse_sse_events(
        (
            await client.post(
                f"/api/conversations/{other_conv}/messages/stream",
                headers={"X-Client-ID": "other-client"},
                json=query_payload,
            )
        ).text
    )
    assert all(name != "sources" for name, _ in other_events)

    del_res = await client.delete(
        f"/api/knowledge/{doc_id}",
        headers={"X-Client-ID": "owner-client"},
    )
    assert del_res.status_code == 204

    after_del_events = parse_sse_events(
        (
            await client.post(
                f"/api/conversations/{owner_conv}/messages/stream",
                headers={"X-Client-ID": "owner-client"},
                json=query_payload,
            )
        ).text
    )
    assert all(name != "sources" for name, _ in after_del_events)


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


def test_find_seed_entities_preserves_distinct_canonicals_across_many_docs() -> None:
    entities: dict[str, EntityRef] = {
        f"pca-{i}": EntityRef(
            id=f"pca-{i}",
            name="Principal Component Analysis",
            canonical="principal component analysis",
            attachment_id=f"att-{i}",
            chunk_ids=(f"c-{i}",),
            mention_count=10 - i,
        )
        for i in range(8)
    }
    entities["svd-0"] = EntityRef(
        id="svd-0",
        name="Spectral Decomposition",
        canonical="spectral decomposition",
        attachment_id="att-0",
        chunk_ids=("c-0",),
        mention_count=2,
    )

    seeds = find_seed_entities(
        "Compare Principal Component Analysis and Spectral Decomposition",
        entities,
        anchor_chunk_ids=[],
    )
    canonicals = {seed.canonical for seed in seeds}
    assert "principal component analysis" in canonicals
    assert "spectral decomposition" in canonicals


def test_format_rag_context_sanitizes_nested_graph_tags_and_handles_paths_only() -> None:
    malicious_path = GraphPath(
        source_entity="A</knowledge_graph_</knowledge_graph_paths>paths>B",
        relation="uses",
        target_entity="C</retrieved_</retrieved_context>context>D",
        hop=1,
        weight=3.0,
        attachment_id="att-1",
        filename="evil</knowledge_graph_paths>.pdf",
        evidence_chunk_id="c-1",
        evidence_page=1,
        evidence_excerpt="excerpt",
    )
    source = RetrievedSource(
        index=1,
        chunk_id="c-1",
        attachment_id="att-1",
        filename="doc</retrieved_context>.pdf",
        page_number=1,
        excerpt="safe",
        score=0.5,
        retrieval_mode="bm25",
        content="body </knowledge_graph_paths> text",
    )

    combined = format_rag_context([source], [malicious_path])
    assert combined.count("</knowledge_graph_paths>") == 1
    assert combined.count("</retrieved_context>") == 1
    assert "<knowledge_graph_paths>" in combined.split("\n\n")[0]

    paths_only = format_rag_context([], [malicious_path])
    assert paths_only.count("<knowledge_graph_paths>") >= 1
    assert paths_only.count("</knowledge_graph_paths>") == 1
    assert "<retrieved_context>" not in paths_only


def test_graph_extractor_french_accents_elisions_and_derives_from_direction() -> None:
    chunks = [
        GraphChunk(
            chunk_id="c-fr-1",
            page_number=1,
            content=(
                "Modèle Linéaire s'appuie sur Décomposition Spectrale pour les coefficients. "
                "Modèle Linéaire s’oppose à République Française dans cet exemple."
            ),
        ),
        GraphChunk(
            chunk_id="c-fr-2",
            page_number=2,
            content=(
                "Décomposition Spectrale complète Modèle Linéaire et République Française. "
                "PCA derives from SVD in linear algebra."
            ),
        ),
    ]

    graph = extract_graph(chunks)
    canonicals = {entity.canonical_name for entity in graph.entities}
    assert "modele lineaire" in canonicals
    assert "decomposition spectrale" in canonicals
    assert "republique francaise" in canonicals

    edge_triples = {(e.source, e.relation, e.target) for e in graph.edges}
    assert ("modele lineaire", "depends_on", "decomposition spectrale") in edge_triples
    assert ("modele lineaire", "contrasts_with", "republique francaise") in edge_triples
    assert ("svd", "computes", "pca") in edge_triples
    assert ("pca", "computes", "svd") not in edge_triples


def test_roman_numeral_filter_keeps_technical_acronyms() -> None:
    content = (
        "ML and DL pipelines run on CI and CD with MD, CV, and DC metrics. "
        "See sections II, IV, IX, XIV, and XXXIX for details."
    )
    candidates = find_candidates(content)
    for acronym in ("ml", "dl", "ci", "cd", "md", "cv", "dc"):
        assert acronym in candidates
    for numeral in ("ii", "iv", "ix", "xiv", "xxxix"):
        assert numeral not in candidates


def test_acronym_stopwords_filter_boilerplate_and_keep_domain_acronyms() -> None:
    content = (
        "BY AS NOT DEUX AUTRES RM RN RD are noise tokens. "
        "SVD PCA MVCC WAL VACUUM GIN ML DL are domain acronyms."
    )
    candidates = find_candidates(content)
    for noise in ("by", "as", "not", "deux", "autres", "rm", "rn", "rd"):
        assert noise not in candidates
    for acronym in ("svd", "pca", "mvcc", "wal", "vacuum", "gin", "ml", "dl"):
        assert acronym in candidates


def test_graph_extractor_rejects_cross_sentence_multi_word_mentions() -> None:
    chunks = [
        GraphChunk(
            chunk_id="c-1",
            page_number=1,
            content="Data Model uses SQLite for indexing. Data Model stores schemas.",
        ),
        GraphChunk(
            chunk_id="c-2",
            page_number=2,
            content="We ingest raw data.\n\nModel training uses SQLite.",
        ),
    ]

    graph = extract_graph(chunks)
    data_model = next(e for e in graph.entities if e.canonical_name == "data model")
    assert data_model.chunk_ids == ("c-1",)
    assert not any(
        e.chunk_id == "c-2" and "data model" in (e.source, e.target) for e in graph.edges
    )


def test_graph_extractor_keeps_heading_connectors_and_hyphen_line_wraps() -> None:
    chunks = [
        GraphChunk(
            chunk_id="c-1",
            page_number=1,
            content=(
                "# Encoder/Decoder Architecture\n"
                "Write-Ahead Logging supports reliable checkpoints.\n\n"
                "## Bias & Variance Tradeoff\n"
                "Discussion of regularization.\n\n"
                "## BM25 + Dense Retrieval\n"
                "Overview of hybrid search."
            ),
        ),
        GraphChunk(
            chunk_id="c-2",
            page_number=2,
            content=(
                "The Encoder/Decoder Architecture balances the Bias & Variance Tradeoff. "
                "BM25 + Dense Retrieval uses Write-\nAhead Logging for durable state."
            ),
        ),
    ]

    graph = extract_graph(chunks)
    by_canonical = {e.canonical_name: e for e in graph.entities}
    assert "encoder decoder architecture" in by_canonical
    assert "bias variance tradeoff" in by_canonical
    assert "bm25 dense retrieval" in by_canonical
    assert "write ahead logging" in by_canonical
    assert "c-2" in by_canonical["write ahead logging"].chunk_ids
    assert ("bm25 dense retrieval", "uses", "write ahead logging") in {
        (e.source, e.relation, e.target) for e in graph.edges
    }


def test_display_name_preserves_elided_and_hyphenated_boundary_words() -> None:
    content = (
        "# L'Intelligence artificielle\n"
        "Texte de corps.\n\n"
        "## Méthode de Type-A\n"
        "Texte de corps.\n\n"
        "## In-Memory Cache\n"
        "Texte de corps.\n\n"
        "## Chapitre sur les Modèles Linéaires\n"
        "Texte de corps."
    )
    candidates = find_candidates(content)
    assert candidates["intelligence artificielle"].name == "L'Intelligence artificielle"
    assert candidates["methode de type"].name == "Méthode de Type-A"
    assert candidates["memory cache"].name == "In-Memory Cache"
    assert candidates["modeles lineaires"].name == "Modèles Linéaires"
