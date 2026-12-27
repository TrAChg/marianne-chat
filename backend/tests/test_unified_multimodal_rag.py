import io
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from google.genai import errors as genai_errors
from PIL import Image

from app.db.database import DatabaseManager
from app.db.models import Attachment, DocumentChunk
from app.services.chat_stream import AssistantStreamContext, stream_assistant_response
from app.services.file_processor import FileProcessor
from app.services.graph_paths import GraphPath
from app.services.graph_store import _finalize_graph_sources, _FinalizeGraphRequest
from app.services.llm_client import ChatAttachment, ChatMessage, LLMService, _build_model_contents
from app.services.rag_chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_document_text,
)
from app.services.rag_context import (
    DETAIL_CONTEXT_BUDGET_CHARS,
    GRAPH_SUPPLEMENT_BUDGET_CHARS,
    MAX_RAG_CONTEXT_CHARS,
    RetrievedSource,
    enforce_graph_paths_budget,
    format_graph_paths,
    format_rag_context,
)
from app.services.rag_expansion import expand_neighbor_chunks
from app.services.visual_grounding import (
    MAX_VISUAL_PAGE_BYTES,
    MAX_VISUAL_PAGE_DIM,
    VisualPageRef,
    prepare_visual_grounding,
    select_and_render_visual_pages,
)
from tests.conftest import FakeChunk, FakeGenAIClient, make_test_settings, parse_sse_events


def _build_pdf_with_drawings(path: Path) -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page(width=400, height=400)
    p1.insert_text((40, 60), "Page 1: Plain text explanation without figures.")

    for page_idx in (2, 3):
        page = doc.new_page(width=400, height=400)
        page.insert_text((40, 40), f"Page {page_idx}: Architecture diagram")
        for i in range(20):
            x = 30 + (i * 15)
            page.draw_rect(pymupdf.Rect(x, 80, x + 10, 140), color=(0.1, 0.2, 0.6))

    pdf_bytes = doc.tobytes()
    doc.close()
    path.write_bytes(pdf_bytes)
    return pdf_bytes


@pytest.mark.asyncio
async def test_dual_budget_graphrag_preserves_detail_and_caps_bridges(tmp_path: Path) -> None:
    db_manager = DatabaseManager(f"sqlite+aiosqlite:///{tmp_path / 'dual_budget.db'}")
    await db_manager.init_db()

    try:
        async with db_manager.session_factory() as db:
            att = Attachment(
                id="att-dual",
                client_id="client-dual",
                filename="manual.pdf",
                mime_type="application/pdf",
                size_bytes=50_000,
                storage_path=str(tmp_path / "manual.pdf"),
                extracted_text="manual",
                is_knowledge_base=True,
            )
            db.add(att)

            chunks: list[DocumentChunk] = []
            for idx in range(15):
                chunks.append(
                    DocumentChunk(
                        id=f"c-{idx}",
                        attachment_id="att-dual",
                        client_id="client-dual",
                        chunk_index=idx,
                        page_number=idx + 1,
                        content=f"Detail section {idx} " + ("x" * 2_900),
                        is_knowledge_base=True,
                    )
                )
            db.add_all(chunks)
            await db.commit()

            baseline = [
                RetrievedSource(
                    index=1,
                    chunk_id="c-2",
                    attachment_id="att-dual",
                    filename="manual.pdf",
                    page_number=3,
                    excerpt="Detail section 2",
                    score=0.95,
                    retrieval_mode="hybrid",
                    content=chunks[2].content,
                    chunk_index=2,
                ),
                RetrievedSource(
                    index=2,
                    chunk_id="c-6",
                    attachment_id="att-dual",
                    filename="manual.pdf",
                    page_number=7,
                    excerpt="Detail section 6",
                    score=0.90,
                    retrieval_mode="hybrid",
                    content=chunks[6].content,
                    chunk_index=6,
                ),
            ]
            bridges = [
                RetrievedSource(
                    index=0,
                    chunk_id=f"c-{idx}",
                    attachment_id="att-dual",
                    filename="manual.pdf",
                    page_number=idx + 1,
                    excerpt=f"Bridge {idx}",
                    score=0.5,
                    retrieval_mode="graph_bridge",
                    content=chunks[idx].content,
                    chunk_index=idx,
                )
                for idx in range(10, 15)
            ]
            graph_paths = [
                GraphPath(
                    source_entity="EntityA",
                    relation="uses",
                    target_entity=f"Entity{i}",
                    hop=1,
                    weight=0.8,
                    attachment_id="att-dual",
                    filename="manual.pdf",
                    evidence_chunk_id=f"c-{10 + i}",
                    evidence_page=11 + i,
                    evidence_excerpt=f"Bridge excerpt {i}",
                )
                for i in range(4)
            ]

            hybrid_detail = await expand_neighbor_chunks(
                db,
                "client-dual",
                baseline,
                query="explain manual details",
                max_context_chars=DETAIL_CONTEXT_BUDGET_CHARS,
            )
            merged = await _finalize_graph_sources(
                db,
                _FinalizeGraphRequest(
                    client_id="client-dual",
                    baseline_sources=baseline,
                    bridge_sources=bridges,
                    graph_paths=graph_paths,
                    query="explain manual details",
                    expand_neighbors=True,
                    max_bridge_chunks=3,
                ),
            )

            hybrid_ids = {s.chunk_id for s in hybrid_detail}
            merged_ids = {s.chunk_id for s in merged}
            assert hybrid_ids.issubset(merged_ids)

            merged_bridges = [s for s in merged if s.retrieval_mode == "graph_bridge"]
            assert len(merged_bridges) <= 3
            graph_len = len(format_graph_paths(graph_paths))
            bridge_chars = sum(len(s.content) for s in merged_bridges)
            assert bridge_chars + graph_len <= GRAPH_SUPPLEMENT_BUDGET_CHARS
            assert [s.index for s in merged] == list(range(1, len(merged) + 1))

            rendered = format_rag_context(merged, graph_paths)
            assert len(rendered) <= MAX_RAG_CONTEXT_CHARS + 1200
    finally:
        await db_manager.dispose()


def test_code_aware_chunker_keeps_repl_and_def_blocks_intact() -> None:
    assert DEFAULT_CHUNK_SIZE == 1600
    assert DEFAULT_CHUNK_OVERLAP == 240

    prose_intro = "Introductory paragraph explaining algorithms. " * 28
    def_block = (
        "def compute_score(items):\n"
        "    total = 0\n\n"
        "    for item in items:\n"
        "        total += item * 2\n"
        "    return total"
    )
    repl_block = (
        ">>> def greet(name):\n"
        "...     return f'Hello {name}'\n\n"
        ">>> greet('Marianne')\n"
        "'Hello Marianne'"
    )
    fenced_block = "```python\nclass Pipeline:\n    def run(self):\n\n        return 'ok'\n```"
    doc = f"{prose_intro}\n\n{def_block}\n\n{repl_block}\n\n{fenced_block}"
    chunks = chunk_document_text(doc)

    contents = [c.content for c in chunks]
    assert any(def_block in c for c in contents)
    assert any(repl_block in c for c in contents)
    assert any(fenced_block in c for c in contents)


@pytest.mark.asyncio
async def test_visual_grounding_renders_pdf_pages_and_respects_multimodal_and_isolation(
    tmp_path: Path,
) -> None:
    db_manager = DatabaseManager(f"sqlite+aiosqlite:///{tmp_path / 'visual.db'}")
    await db_manager.init_db()
    file_processor = FileProcessor(
        str(tmp_path / "uploads"),
        max_upload_bytes=10 * 1024 * 1024,
    )
    pdf_path = tmp_path / "uploads" / "diagram.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    _build_pdf_with_drawings(pdf_path)

    try:
        async with db_manager.session_factory() as db:
            att = Attachment(
                id="att-pdf-vis",
                client_id="client-a",
                filename="diagram.pdf",
                mime_type="application/pdf",
                size_bytes=pdf_path.stat().st_size,
                storage_path=str(pdf_path),
                extracted_text="[Page 1]\ntext\n[Page 2]\ndiag\n[Page 3]\ndiag2",
                is_knowledge_base=True,
            )
            missing_att = Attachment(
                id="att-pdf-missing",
                client_id="client-a",
                filename="missing.pdf",
                mime_type="application/pdf",
                size_bytes=100,
                storage_path=str(tmp_path / "uploads" / "does_not_exist.pdf"),
                extracted_text="missing",
                is_knowledge_base=True,
            )
            db.add_all([att, missing_att])
            await db.commit()

            sources = [
                RetrievedSource(
                    index=1,
                    chunk_id="c1",
                    attachment_id="att-pdf-vis",
                    filename="diagram.pdf",
                    page_number=1,
                    excerpt="p1",
                    score=0.99,
                    retrieval_mode="hybrid",
                ),
                RetrievedSource(
                    index=2,
                    chunk_id="c2",
                    attachment_id="att-pdf-vis",
                    filename="diagram.pdf",
                    page_number=2,
                    excerpt="p2",
                    score=0.95,
                    retrieval_mode="hybrid",
                ),
                RetrievedSource(
                    index=3,
                    chunk_id="c3",
                    attachment_id="att-pdf-vis",
                    filename="diagram.pdf",
                    page_number=3,
                    excerpt="p3",
                    score=0.90,
                    retrieval_mode="hybrid",
                ),
            ]

            rendered = await select_and_render_visual_pages(
                db,
                file_processor,
                client_id="client-a",
                sources=sources,
                query="Explain the architecture",
                max_pages=2,
            )
            assert [img.ref.page_number for img in rendered] == [2, 3]
            for img in rendered:
                assert img.mime_type == "image/jpeg"
                assert img.ref.reason == "has_visuals"
                assert img.data.startswith(b"\xff\xd8\xff")
                assert len(img.data) <= MAX_VISUAL_PAGE_BYTES

            visual_query_rendered = await select_and_render_visual_pages(
                db,
                file_processor,
                client_id="client-a",
                sources=sources[:1],
                query="Montre le schéma de la page 1",
                max_pages=2,
            )
            assert len(visual_query_rendered) == 1
            assert visual_query_rendered[0].ref.page_number == 1
            assert visual_query_rendered[0].ref.reason == "visual_query"

            isolated = await select_and_render_visual_pages(
                db,
                file_processor,
                client_id="client-b",
                sources=sources,
                query="Explain the diagram",
                max_pages=2,
            )
            assert isolated == []

            missing_res = await select_and_render_visual_pages(
                db,
                file_processor,
                client_id="client-a",
                sources=[
                    RetrievedSource(
                        index=1,
                        chunk_id="cm",
                        attachment_id="att-pdf-missing",
                        filename="missing.pdf",
                        page_number=1,
                        excerpt="m",
                        score=0.9,
                        retrieval_mode="hybrid",
                    )
                ],
                query="diagram",
            )
            assert missing_res == []

            history = [ChatMessage(role="user", content="Explique l'architecture")]
            updated_history, refs = await prepare_visual_grounding(
                db,
                file_processor,
                history,
                client_id="client-a",
                sources=sources,
                query="Explain architecture",
            )
            assert len(refs) == 2
            assert len(updated_history[0].attachments) == 2
            assert all(
                isinstance(a, ChatAttachment) and a.is_visual_page
                for a in updated_history[0].attachments
            )

            gemini_contents, _ = _build_model_contents("gemini-3.5-flash-lite", updated_history, "")
            gemini_parts = gemini_contents[0].parts or []
            assert any(
                p.inline_data is not None and p.inline_data.mime_type == "image/jpeg"
                for p in gemini_parts
            )
            assert any(
                p.text is not None and "[Page visuelle extraite du PDF :" in p.text
                for p in gemini_parts
            )

            gemma_contents, _ = _build_model_contents("gemma-4-31b-it", updated_history, "")
            gemma_parts = gemma_contents[0].parts or []
            assert all(p.inline_data is None for p in gemma_parts)
            assert not any(
                p.text is not None and "Page visuelle extraite" in p.text for p in gemma_parts
            )
    finally:
        await db_manager.dispose()


@pytest.mark.asyncio
async def test_sse_sources_event_includes_visual_pages_when_present(tmp_path: Path) -> None:
    db_manager = DatabaseManager(f"sqlite+aiosqlite:///{tmp_path / 'sse_vis.db'}")
    await db_manager.init_db()
    settings = make_test_settings(tmp_path, GEMINI_API_KEY="fake-key")

    async def handler(_model: str, _contents: Any, _config: Any):
        yield FakeChunk("Voici l'analyse du schéma.")

    llm_service = LLMService(settings=settings, client=FakeGenAIClient(handler))
    ctx = AssistantStreamContext(
        db_manager=db_manager,
        llm_service=llm_service,
        conversation_id="conv-vis",
        user_message_id="u-1",
        chat_history=[ChatMessage(role="user", content="Explique")],
        system_prompt="",
        requested_model="gemini-3.5-flash-lite",
        should_auto_title=False,
        first_user_prompt="Explique",
        sources=[],
        graph_paths=[],
        visual_pages=[
            VisualPageRef(
                attachment_id="att-1",
                filename="diagram.pdf",
                page_number=2,
                reason="has_visuals",
            )
        ],
    )

    try:
        frames = [frame async for frame in stream_assistant_response(ctx)]
        events = parse_sse_events("".join(frames))
        sources_payload = next(payload for name, payload in events if name == "sources")
        assert sources_payload["visual_pages"] == [
            {
                "attachment_id": "att-1",
                "filename": "diagram.pdf",
                "page_number": 2,
                "reason": "has_visuals",
            }
        ]
    finally:
        await db_manager.dispose()


@pytest.mark.asyncio
async def test_visual_grounding_ranks_by_tier_global_multi_pdf_order_and_bounds_pixmap(
    tmp_path: Path,
) -> None:
    db_manager = DatabaseManager(f"sqlite+aiosqlite:///{tmp_path / 'visual_order.db'}")
    await db_manager.init_db()
    file_processor = FileProcessor(
        str(tmp_path / "uploads"),
        max_upload_bytes=10 * 1024 * 1024,
    )
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    def build_drawing_pdf(path: Path, num_pages: int, size: float = 400.0) -> None:
        doc = pymupdf.open()
        for p in range(1, num_pages + 1):
            page = doc.new_page(width=size, height=size)
            page.insert_text((40, 40), f"{path.name} p{p}")
            for i in range(20):
                x = 20 + (i * 10)
                page.draw_rect(pymupdf.Rect(x, 60, x + 6, 100), color=(0.1, 0.3, 0.7))
        path.write_bytes(doc.tobytes())
        doc.close()

    pdf_a = uploads_dir / "doc_a.pdf"
    pdf_b = uploads_dir / "doc_b.pdf"
    pdf_c = uploads_dir / "doc_c.pdf"
    pdf_huge = uploads_dir / "huge_mediabox.pdf"
    build_drawing_pdf(pdf_a, 3)
    build_drawing_pdf(pdf_b, 2)
    build_drawing_pdf(pdf_c, 1)
    build_drawing_pdf(pdf_huge, 1, size=14_400.0)

    try:
        async with db_manager.session_factory() as db:
            db.add_all(
                [
                    Attachment(
                        id="att-a",
                        client_id="client-order",
                        filename="doc_a.pdf",
                        mime_type="application/pdf",
                        size_bytes=pdf_a.stat().st_size,
                        storage_path=str(pdf_a),
                        extracted_text="a",
                        is_knowledge_base=True,
                    ),
                    Attachment(
                        id="att-b",
                        client_id="client-order",
                        filename="doc_b.pdf",
                        mime_type="application/pdf",
                        size_bytes=pdf_b.stat().st_size,
                        storage_path=str(pdf_b),
                        extracted_text="b",
                        is_knowledge_base=True,
                    ),
                    Attachment(
                        id="att-c",
                        client_id="client-order",
                        filename="doc_c.pdf",
                        mime_type="application/pdf",
                        size_bytes=pdf_c.stat().st_size,
                        storage_path=str(pdf_c),
                        extracted_text="c",
                        is_knowledge_base=True,
                    ),
                    Attachment(
                        id="att-huge",
                        client_id="client-order",
                        filename="huge_mediabox.pdf",
                        mime_type="application/pdf",
                        size_bytes=pdf_huge.stat().st_size,
                        storage_path=str(pdf_huge),
                        extracted_text="huge",
                        is_knowledge_base=True,
                    ),
                ]
            )
            await db.commit()

            # Primary RAG hit (RRF ~0.032) and neighbor (~0.029) must beat graph_bridge (weight 8.0)
            tier_sources = [
                RetrievedSource(
                    index=1,
                    chunk_id="b-1",
                    attachment_id="att-a",
                    filename="doc_a.pdf",
                    page_number=3,
                    excerpt="bridge",
                    score=8.0,
                    retrieval_mode="graph_bridge",
                ),
                RetrievedSource(
                    index=2,
                    chunk_id="n-1",
                    attachment_id="att-a",
                    filename="doc_a.pdf",
                    page_number=2,
                    excerpt="neighbor",
                    score=0.029,
                    retrieval_mode="neighbor",
                ),
                RetrievedSource(
                    index=3,
                    chunk_id="h-1",
                    attachment_id="att-a",
                    filename="doc_a.pdf",
                    page_number=1,
                    excerpt="primary",
                    score=0.032,
                    retrieval_mode="hybrid",
                ),
            ]
            tier_rendered = await select_and_render_visual_pages(
                db,
                file_processor,
                client_id="client-order",
                sources=tier_sources,
                query="explain",
                max_pages=2,
            )
            assert [img.ref.page_number for img in tier_rendered] == [1, 2]

            # Multi-PDF global order: att-a p1 (#1), att-b p1 (#2) must beat att-a p2 (#3)
            # and att-c (#4) should not even be read from disk once top-2 are filled.
            read_paths: list[str] = []
            orig_read = file_processor.read_bytes

            async def tracked_read(storage_path: str) -> bytes | None:
                read_paths.append(storage_path)
                return await orig_read(storage_path)

            file_processor.read_bytes = tracked_read  # type: ignore[method-assign]
            multi_sources = [
                RetrievedSource(
                    index=1,
                    chunk_id="m1",
                    attachment_id="att-a",
                    filename="doc_a.pdf",
                    page_number=1,
                    excerpt="a1",
                    score=0.033,
                    retrieval_mode="hybrid",
                ),
                RetrievedSource(
                    index=2,
                    chunk_id="m2",
                    attachment_id="att-b",
                    filename="doc_b.pdf",
                    page_number=1,
                    excerpt="b1",
                    score=0.030,
                    retrieval_mode="hybrid",
                ),
                RetrievedSource(
                    index=3,
                    chunk_id="m3",
                    attachment_id="att-a",
                    filename="doc_a.pdf",
                    page_number=2,
                    excerpt="a2",
                    score=0.020,
                    retrieval_mode="hybrid",
                ),
                RetrievedSource(
                    index=4,
                    chunk_id="m4",
                    attachment_id="att-c",
                    filename="doc_c.pdf",
                    page_number=1,
                    excerpt="c1",
                    score=0.015,
                    retrieval_mode="hybrid",
                ),
            ]
            multi_rendered = await select_and_render_visual_pages(
                db,
                file_processor,
                client_id="client-order",
                sources=multi_sources,
                query="explain",
                max_pages=2,
            )
            assert [(img.ref.attachment_id, img.ref.page_number) for img in multi_rendered] == [
                ("att-a", 1),
                ("att-b", 1),
            ]
            assert read_paths == [str(pdf_a), str(pdf_b)]

            # Huge /MediaBox [0 0 14400 14400] must render with bounded pixmap dimensions
            huge_rendered = await select_and_render_visual_pages(
                db,
                file_processor,
                client_id="client-order",
                sources=[
                    RetrievedSource(
                        index=1,
                        chunk_id="huge-1",
                        attachment_id="att-huge",
                        filename="huge_mediabox.pdf",
                        page_number=1,
                        excerpt="huge",
                        score=0.033,
                        retrieval_mode="hybrid",
                    )
                ],
                query="explain",
                max_pages=1,
            )
            assert len(huge_rendered) == 1
            assert len(huge_rendered[0].data) <= MAX_VISUAL_PAGE_BYTES
            with Image.open(io.BytesIO(huge_rendered[0].data)) as decoded:
                assert max(decoded.size) <= MAX_VISUAL_PAGE_DIM
    finally:
        await db_manager.dispose()


@pytest.mark.asyncio
async def test_sse_omits_visual_pages_when_falling_back_to_text_only_model(
    tmp_path: Path,
) -> None:
    db_manager = DatabaseManager(f"sqlite+aiosqlite:///{tmp_path / 'sse_gemma.db'}")
    await db_manager.init_db()
    settings = make_test_settings(tmp_path, GEMINI_API_KEY="fake-key")

    async def fallback_handler(
        model: str, _contents: Any, _config: Any
    ) -> AsyncIterator[FakeChunk]:
        if model.startswith("gemini-"):
            raise genai_errors.APIError(429, {"error": {"message": "Quota exceeded"}})
        yield FakeChunk("Text-only fallback answer.")

    llm_service = LLMService(settings=settings, client=FakeGenAIClient(fallback_handler))
    visual_ref = VisualPageRef(
        attachment_id="att-1",
        filename="diagram.pdf",
        page_number=2,
        reason="has_visuals",
    )

    try:
        ctx_visual_only = AssistantStreamContext(
            db_manager=db_manager,
            llm_service=llm_service,
            conversation_id="conv-gemma-1",
            user_message_id="u-1",
            chat_history=[ChatMessage(role="user", content="Explique")],
            system_prompt="",
            requested_model="gemini-3.5-flash-lite",
            should_auto_title=False,
            first_user_prompt="Explique",
            sources=[],
            graph_paths=[],
            visual_pages=[visual_ref],
        )
        frames_only = [frame async for frame in stream_assistant_response(ctx_visual_only)]
        events_only = parse_sse_events("".join(frames_only))
        meta_payload = next(payload for name, payload in events_only if name == "meta")
        assert meta_payload["model_used"] == "gemma-4-31b-it"
        assert not any(name == "sources" for name, _ in events_only)

        ctx_with_sources = AssistantStreamContext(
            db_manager=db_manager,
            llm_service=llm_service,
            conversation_id="conv-gemma-2",
            user_message_id="u-2",
            chat_history=[ChatMessage(role="user", content="Explique")],
            system_prompt="",
            requested_model="gemini-3.5-flash-lite",
            should_auto_title=False,
            first_user_prompt="Explique",
            sources=[
                RetrievedSource(
                    index=1,
                    chunk_id="c-1",
                    attachment_id="att-1",
                    filename="diagram.pdf",
                    page_number=2,
                    excerpt="text excerpt",
                    score=0.03,
                    retrieval_mode="bm25",
                )
            ],
            graph_paths=[],
            visual_pages=[visual_ref],
        )
        frames_both = [frame async for frame in stream_assistant_response(ctx_with_sources)]
        events_both = parse_sse_events("".join(frames_both))
        sources_payload = next(payload for name, payload in events_both if name == "sources")
        assert len(sources_payload["sources"]) == 1
        assert "visual_pages" not in sources_payload
    finally:
        await db_manager.dispose()


@pytest.mark.asyncio
async def test_dual_budget_strict_bridge_fit_and_graph_paths_cap_preserve_detail_citations(
    tmp_path: Path,
) -> None:
    db_manager = DatabaseManager(f"sqlite+aiosqlite:///{tmp_path / 'strict_budget.db'}")
    await db_manager.init_db()

    try:
        async with db_manager.session_factory() as db:
            detail_sources = [
                RetrievedSource(
                    index=i + 1,
                    chunk_id=f"d-{i}",
                    attachment_id="att-s",
                    filename="book.pdf",
                    page_number=10 + i,
                    excerpt=f"DETAIL_MARKER_{i}",
                    score=0.033 - (i * 0.001),
                    retrieval_mode="hybrid",
                    content=f"DETAIL_MARKER_{i} " + ("d" * 2_950),
                    chunk_index=10 + i,
                )
                for i in range(8)
            ]
            assert sum(len(s.content) for s in detail_sources) <= DETAIL_CONTEXT_BUDGET_CHARS

            # Construct graph_paths totaling ~7,000 chars, leaving ~1,000 chars of supplement budget
            long_paths = [
                GraphPath(
                    source_entity=f"SubsystemComponentAlphaNumber{i}_" + ("A" * 160),
                    relation="depends_on",
                    target_entity=f"SubsystemComponentBetaNumber{i}_" + ("B" * 160),
                    hop=1,
                    weight=2.0,
                    attachment_id="att-s",
                    filename="architecture_reference_manual.pdf",
                    evidence_chunk_id=f"b-{i}",
                    evidence_page=1 + i,
                    evidence_excerpt="bridge",
                )
                for i in range(18)
            ]
            # First 18 paths exceed 8,000 chars; trimming must cap formatted output <= 8,000
            raw_len = len(format_graph_paths(long_paths))
            assert raw_len < 12_000 and raw_len > GRAPH_SUPPLEMENT_BUDGET_CHARS
            trimmed_paths = enforce_graph_paths_budget(long_paths, GRAPH_SUPPLEMENT_BUDGET_CHARS)
            assert len(format_graph_paths(trimmed_paths)) <= GRAPH_SUPPLEMENT_BUDGET_CHARS
            assert len(trimmed_paths) > 0

            # Use 16 paths (~6,700 chars -> ~1,300 chars remaining) with a 1,600-char bridge
            # followed by a 600-char bridge; strict fit must skip 1,600 and keep 600.
            tight_paths = enforce_graph_paths_budget(long_paths, 7_100)
            tight_len = len(format_graph_paths(tight_paths))
            remaining = GRAPH_SUPPLEMENT_BUDGET_CHARS - tight_len
            assert 800 <= remaining < 1_600

            bridges = [
                RetrievedSource(
                    index=0,
                    chunk_id="b-too-big",
                    attachment_id="att-s",
                    filename="book.pdf",
                    page_number=1,
                    excerpt="oversized bridge",
                    score=5.0,
                    retrieval_mode="graph_bridge",
                    content="OVERSIZED_BRIDGE " + ("z" * 1_600),
                    chunk_index=1,
                ),
                RetrievedSource(
                    index=0,
                    chunk_id="b-fits",
                    attachment_id="att-s",
                    filename="book.pdf",
                    page_number=2,
                    excerpt="small bridge",
                    score=4.0,
                    retrieval_mode="graph_bridge",
                    content="FITTING_BRIDGE " + ("y" * 500),
                    chunk_index=2,
                ),
            ]
            merged = await _finalize_graph_sources(
                db,
                _FinalizeGraphRequest(
                    client_id="client-s",
                    baseline_sources=detail_sources,
                    bridge_sources=bridges,
                    graph_paths=tight_paths,
                    query="explain",
                    expand_neighbors=False,
                    max_bridge_chunks=3,
                ),
            )
            merged_ids = {s.chunk_id for s in merged}
            assert "b-too-big" not in merged_ids
            assert "b-fits" in merged_ids
            assert {s.chunk_id for s in detail_sources}.issubset(merged_ids)
            assert (
                len(format_graph_paths(tight_paths)) + sum(len(s.content) for s in merged)
                <= MAX_RAG_CONTEXT_CHARS
            )

            rendered = format_rag_context(merged, tight_paths)
            for source in merged:
                assert f"[{source.index}] Source : book.pdf" in rendered
            for i in range(8):
                assert f"DETAIL_MARKER_{i}" in rendered
    finally:
        await db_manager.dispose()


def test_code_aware_chunker_handles_fences_and_splits_consecutive_top_level_defs() -> None:
    # 1. Inline triple-backtick span at line start must not lock fence mode
    inline_doc = (
        "```foo``` returns bar when invoked.\n\n"
        + ("First normal paragraph about caching. " * 25)
        + "\n\n"
        + ("Second normal paragraph about indexing. " * 25)
    )
    inline_chunks = chunk_document_text(inline_doc, chunk_size=1200, chunk_overlap=100)
    assert len(inline_chunks) >= 2
    assert any("First normal paragraph" in c.content for c in inline_chunks)
    assert any("Second normal paragraph" in c.content for c in inline_chunks)

    # 2. Inner ~~~ line inside ``` fence does not close fence; closing ``` resets in_code
    fenced_with_tilde = '```python\ndef show():\n    sep = """\n~~~\n"""\n\n    return sep\n```'
    after_fence_fn = "def separate_after_fence():\n" + ("    step = 1\n" * 60) + "    return step"
    fence_doc = f"{fenced_with_tilde}\n\n{after_fence_fn}"
    fence_chunks = chunk_document_text(fence_doc, chunk_size=900, chunk_overlap=80)
    assert any(fenced_with_tilde in c.content for c in fence_chunks)
    assert any(after_fence_fn in c.content for c in fence_chunks)

    # 3. Consecutive top-level def/@decorator blocks separated by single blank lines must not merge
    funcs = [
        f"@logged\ndef handler_{i}(value):\n"
        + "".join(f"    item_{j} = value + {j}\n" for j in range(18))
        + f"    return item_17 + {i}"
        for i in range(4)
    ]
    assert all(400 < len(fn) < 700 for fn in funcs)
    combined_funcs = "\n\n".join(funcs)
    assert len(combined_funcs) > DEFAULT_CHUNK_SIZE

    func_chunks = chunk_document_text(combined_funcs)
    contents = [c.content for c in func_chunks]
    for fn in funcs:
        assert any(fn in chunk_text for chunk_text in contents)
