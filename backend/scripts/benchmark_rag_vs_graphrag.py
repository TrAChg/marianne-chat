import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from sqlalchemy import func, select

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import Settings  # noqa: E402
from app.db.database import DatabaseManager  # noqa: E402
from app.db.models import Attachment, GraphEdge, GraphEntity, new_uuid  # noqa: E402
from app.services.graph_store import GraphPath, retrieve_graph_rag  # noqa: E402
from app.services.rag_context import RetrievedSource  # noqa: E402
from app.services.rag_embeddings import EmbeddingService  # noqa: E402
from app.services.rag_store import index_attachment, retrieve_hybrid  # noqa: E402


def _extract_pdf_pages(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"[Page {idx}]\n{text}")
    return "\n\n".join(pages)


def _page_span(pages: list[int]) -> int:
    return (max(pages) - min(pages)) if len(pages) >= 2 else 0


def _unique_pages(sources: list[RetrievedSource]) -> list[int]:
    return sorted({s.page_number for s in sources if s.page_number is not None})


def _format_path(path: GraphPath) -> str:
    page_part = f" · p. {path.evidence_page}" if path.evidence_page is not None else ""
    return f"{path.source_entity} --[{path.relation}]--> {path.target_entity}{page_part}"


async def _run_single_query(
    db_manager: DatabaseManager,
    embedding_service: EmbeddingService,
    client_id: str,
    attachment_id: str,
    query: str,
    top_k: int,
) -> dict[str, Any]:
    async with db_manager.session_factory() as db:
        t0 = time.perf_counter()
        rag_sources = await retrieve_hybrid(
            db,
            embedding_service,
            client_id=client_id,
            conversation_id="",
            query=query,
            top_k=top_k,
        )
        rag_ms = round((time.perf_counter() - t0) * 1000, 2)

        t1 = time.perf_counter()
        graph_sources, graph_paths = await retrieve_graph_rag(
            db,
            embedding_service,
            client_id=client_id,
            conversation_id="",
            query=query,
            attachment_ids=[attachment_id],
            top_k=top_k,
        )
        graph_ms = round((time.perf_counter() - t1) * 1000, 2)

    rag_pages = _unique_pages(rag_sources)
    graph_pages = _unique_pages(graph_sources)
    new_bridge_pages = sorted(set(graph_pages) - set(rag_pages))
    return {
        "query": query,
        "rag_pages": rag_pages,
        "graphrag_pages": graph_pages,
        "new_bridge_pages": new_bridge_pages,
        "chapter_page_span_rag": _page_span(rag_pages),
        "chapter_page_span_graphrag": _page_span(graph_pages),
        "graph_paths_found": len(graph_paths),
        "rag_latency_ms": rag_ms,
        "graphrag_latency_ms": graph_ms,
        "sample_paths": [_format_path(p) for p in graph_paths[:5]],
    }


async def run_benchmark(pdf_path: Path, queries: list[str], top_k: int) -> dict[str, Any]:
    extracted = _extract_pdf_pages(pdf_path)
    if not extracted:
        raise ValueError(f"No extractable text found in {pdf_path}")

    with tempfile.TemporaryDirectory() as tmpdir:
        db_url = f"sqlite+aiosqlite:///{Path(tmpdir) / 'bench.db'}"
        db_manager = DatabaseManager(db_url)
        await db_manager.init_db()
        settings = Settings(GEMINI_API_KEY="", RAG_MAX_CHUNKS_PER_DOC=2000)
        embedding_service = EmbeddingService(client=None, settings=settings)
        client_id = "benchmark-client"
        attachment_id = new_uuid()

        try:
            async with db_manager.session_factory() as db:
                att = Attachment(
                    id=attachment_id,
                    client_id=client_id,
                    filename=pdf_path.name,
                    mime_type="application/pdf",
                    size_bytes=pdf_path.stat().st_size,
                    storage_path=str(pdf_path),
                    extracted_text=extracted,
                    is_knowledge_base=True,
                )
                db.add(att)
                t0 = time.perf_counter()
                chunk_count = await index_attachment(
                    db,
                    att,
                    embedding_service,
                    max_chunks=settings.RAG_MAX_CHUNKS_PER_DOC,
                )
                graph_index_ms = round((time.perf_counter() - t0) * 1000, 2)
                await db.commit()

                entity_count = int(
                    (
                        await db.execute(
                            select(func.count()).where(GraphEntity.attachment_id == attachment_id)
                        )
                    ).scalar_one()
                )
                edge_count = int(
                    (
                        await db.execute(
                            select(func.count()).where(GraphEdge.attachment_id == attachment_id)
                        )
                    ).scalar_one()
                )

            results = [
                await _run_single_query(
                    db_manager, embedding_service, client_id, attachment_id, q, top_k
                )
                for q in queries
            ]
        finally:
            await db_manager.dispose()

    return {
        "pdf": str(pdf_path),
        "size_mb": round(pdf_path.stat().st_size / (1024 * 1024), 2),
        "chunk_count": chunk_count,
        "entity_count": entity_count,
        "edge_count": edge_count,
        "graph_index_ms": graph_index_ms,
        "queries": results,
    }


def _print_report(report: dict[str, Any]) -> None:
    print(
        f"\nPDF: {report['pdf']} ({report['size_mb']} MB) | "
        f"Chunks: {report['chunk_count']} | Entities: {report['entity_count']} | "
        f"Edges: {report['edge_count']} | Index time: {report['graph_index_ms']} ms\n"
    )
    header = (
        f"{'Query':<36} | {'RAG pages':<16} | {'GraphRAG pages':<18} | "
        f"{'Bridge':<10} | {'Span R/G':<8} | {'Paths':<5} | {'ms R/G'}"
    )
    print(header)
    print("-" * len(header))
    for item in report["queries"]:
        q_short = (item["query"][:33] + "...") if len(item["query"]) > 36 else item["query"]
        rag_p = ",".join(map(str, item["rag_pages"])) or "-"
        graph_p = ",".join(map(str, item["graphrag_pages"])) or "-"
        bridge_p = ",".join(map(str, item["new_bridge_pages"])) or "-"
        span = f"{item['chapter_page_span_rag']}/{item['chapter_page_span_graphrag']}"
        lat = f"{item['rag_latency_ms']}/{item['graphrag_latency_ms']}"
        print(
            f"{q_short:<36} | {rag_p:<16} | {graph_p:<18} | "
            f"{bridge_p:<10} | {span:<8} | {item['graph_paths_found']:<5} | {lat}"
        )
        for sample in item["sample_paths"]:
            print(f"    -> {sample}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark standard RAG vs SQLite GraphRAG.")
    parser.add_argument("--pdf", required=True, type=Path, help="Path to PDF document")
    parser.add_argument(
        "--query",
        action="append",
        required=True,
        dest="queries",
        help="Query to benchmark (can be specified multiple times)",
    )
    parser.add_argument("--top-k", type=int, default=6, help="Baseline Top-k chunk count")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    if not args.pdf.exists():
        raise SystemExit(f"PDF not found: {args.pdf}")

    report = asyncio.run(run_benchmark(args.pdf, args.queries, args.top_k))
    _print_report(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
