"""Reproducible benchmark comparing Marianne Chat Hybrid RAG vs raw full-PDF context.

Measures indexing time, pages/chunks indexed, retrieval latency, prompt size and token
reduction, Gemma 4 16K TPM ceiling fit, and exact retrieved page numbers + excerpts.
Optionally compares real Gemini TTFT and answer quality when ``--live-llm`` is passed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pymupdf
from google import genai
from google.genai import types

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import Settings  # noqa: E402
from app.db.database import DatabaseManager  # noqa: E402
from app.db.models import Attachment  # noqa: E402
from app.services.file_processor import _extract_pdf_text_and_outline  # noqa: E402
from app.services.query_intent import is_global_overview_query  # noqa: E402
from app.services.rag_embeddings import EmbeddingService, estimate_token_count  # noqa: E402
from app.services.rag_store import (  # noqa: E402
    format_rag_context,
    index_attachment,
    load_scoped_document_outline,
    retrieve_hybrid,
)

DEFAULT_QUERIES: tuple[str, ...] = (
    "what is Partition floue ?",
    "Tell me about regle minisant risque ?",
)
DEFAULT_GEMMA_TPM_LIMIT = 16_000
DEFAULT_LIVE_MODEL = "gemini-2.5-flash-lite"


@dataclass(frozen=True)
class LiveLlmResult:
    mode: str
    model: str
    ok: bool
    ttft_ms: float | None
    total_ms: float
    answer_excerpt: str
    error: str | None = None


@dataclass(frozen=True)
class QueryBenchmarkResult:
    query: str
    retrieval_ms: float
    rag_context_chars: int
    rag_est_tokens: int
    raw_pdf_chars: int
    raw_est_tokens: int
    token_reduction_pct: float
    rag_fits_gemma_16k: bool
    raw_fits_gemma_16k: bool
    retrieved_pages: list[int | None]
    retrieved_excerpts: list[str]
    live_rag: LiveLlmResult | None = None
    live_raw: LiveLlmResult | None = None


@dataclass(frozen=True)
class BenchmarkOptions:
    top_k: int = 6
    gemma_tpm_limit: int = DEFAULT_GEMMA_TPM_LIMIT
    use_embeddings: bool = False
    live_llm: bool = False
    live_model: str = DEFAULT_LIVE_MODEL


@dataclass(frozen=True)
class PdfBenchmarkReport:
    pdf_path: str
    size_mb: float
    page_count: int
    extracted_chars: int
    extracted_est_tokens: int
    index_ms: float
    chunks_indexed: int
    embedding_status: str
    queries: list[QueryBenchmarkResult]


async def _run_live_llm_probe(
    client: genai.Client,
    model: str,
    prompt: str,
    mode: str,
) -> LiveLlmResult:
    started = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []
    try:
        stream = await client.aio.models.generate_content_stream(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=256),
        )
        async for chunk in stream:
            piece = getattr(chunk, "text", None) or ""
            if piece and ttft_ms is None:
                ttft_ms = round((time.perf_counter() - started) * 1000.0, 2)
            chunks.append(piece)
        total_ms = round((time.perf_counter() - started) * 1000.0, 2)
        answer = " ".join("".join(chunks).split())
        return LiveLlmResult(
            mode=mode,
            model=model,
            ok=True,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            answer_excerpt=answer[:260],
        )
    except Exception as exc:
        total_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return LiveLlmResult(
            mode=mode,
            model=model,
            ok=False,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            answer_excerpt="",
            error=str(exc)[:240],
        )


async def _benchmark_single_query(
    session: Any,
    embed_svc: EmbeddingService,
    query: str,
    extracted: str,
    options: BenchmarkOptions,
    live_client: genai.Client | None,
) -> QueryBenchmarkResult:
    raw_chars = len(extracted)
    raw_tokens = estimate_token_count(extracted) if extracted else 0
    q_start = time.perf_counter()
    sources = await retrieve_hybrid(
        session,
        embed_svc,
        client_id="bench-client",
        conversation_id="bench-conv",
        query=query,
        top_k=options.top_k,
    )
    document_outline = (
        await load_scoped_document_outline(session, "bench-client", "bench-conv")
        if is_global_overview_query(query)
        else ""
    )
    retrieval_ms = round((time.perf_counter() - q_start) * 1000.0, 2)
    rag_ctx = format_rag_context(sources, document_outline=document_outline)
    rag_chars = len(rag_ctx)
    rag_tokens = estimate_token_count(rag_ctx) if rag_ctx else 0
    reduction = round((1.0 - (rag_tokens / raw_tokens)) * 100.0, 2) if raw_tokens > 0 else 0.0

    live_rag: LiveLlmResult | None = None
    live_raw: LiveLlmResult | None = None
    if live_client is not None:
        rag_prompt = f"{rag_ctx}\n\nQuestion: {query}"
        raw_prompt = f"Document:\n{extracted}\n\nQuestion: {query}"
        live_rag = await _run_live_llm_probe(
            live_client, options.live_model, rag_prompt, "hybrid_rag"
        )
        live_raw = await _run_live_llm_probe(
            live_client, options.live_model, raw_prompt, "raw_full_pdf"
        )

    return QueryBenchmarkResult(
        query=query,
        retrieval_ms=retrieval_ms,
        rag_context_chars=rag_chars,
        rag_est_tokens=rag_tokens,
        raw_pdf_chars=raw_chars,
        raw_est_tokens=raw_tokens,
        token_reduction_pct=reduction,
        rag_fits_gemma_16k=rag_tokens <= options.gemma_tpm_limit,
        raw_fits_gemma_16k=raw_tokens <= options.gemma_tpm_limit,
        retrieved_pages=[s.page_number for s in sources],
        retrieved_excerpts=[
            f"[p.{s.page_number} | {s.retrieval_mode}] {s.excerpt[:120]}" for s in sources[:3]
        ],
        live_rag=live_rag,
        live_raw=live_raw,
    )


def _resolve_gemini_api_key(options: BenchmarkOptions) -> str:
    if not (options.use_embeddings or options.live_llm):
        return ""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        env_file = BACKEND_ROOT / ".env"
        if env_file.is_file():
            api_key = Settings(_env_file=env_file).GEMINI_API_KEY.strip()  # type: ignore[call-arg]
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is required when --use-embeddings or --live-llm is enabled "
            f"(set GEMINI_API_KEY in the environment or in {BACKEND_ROOT / '.env'})."
        )
    return api_key


async def benchmark_pdf(
    pdf_path: Path,
    queries: list[str],
    options: BenchmarkOptions,
) -> PdfBenchmarkReport:
    api_key = _resolve_gemini_api_key(options)
    raw_bytes = pdf_path.read_bytes()
    size_mb = round(len(raw_bytes) / (1024 * 1024), 2)
    with pymupdf.open(str(pdf_path)) as doc:
        page_count = len(doc)
    extracted_raw, outline_json = _extract_pdf_text_and_outline(raw_bytes)
    extracted = extracted_raw or ""
    raw_chars = len(extracted)
    raw_tokens = estimate_token_count(extracted) if extracted else 0

    with tempfile.TemporaryDirectory(prefix="marianne_rag_bench_") as tmp_dir:
        settings = Settings(
            GEMINI_API_KEY=api_key if options.use_embeddings else "",
            DATABASE_URL=f"sqlite+aiosqlite:///{tmp_dir}/bench.db",
            UPLOAD_DIR=tmp_dir,
            RAG_TOP_K=options.top_k,
        )
        db_manager = DatabaseManager(settings.DATABASE_URL)
        embed_svc = EmbeddingService(settings=settings)
        await db_manager.init_db()
        live_client = genai.Client(api_key=api_key) if options.live_llm else None

        try:
            async with db_manager.session_factory() as session:
                att = Attachment(
                    client_id="bench-client",
                    filename=pdf_path.name,
                    mime_type="application/pdf",
                    size_bytes=len(raw_bytes),
                    storage_path=str(pdf_path),
                    extracted_text=extracted,
                    outline_json=outline_json,
                    is_knowledge_base=True,
                )
                session.add(att)
                t0 = time.perf_counter()
                chunks_indexed = await index_attachment(
                    session,
                    att,
                    embed_svc,
                    max_chunks=settings.RAG_MAX_CHUNKS_PER_DOC,
                )
                await session.commit()
                index_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                query_results = [
                    await _benchmark_single_query(
                        session, embed_svc, query, extracted, options, live_client
                    )
                    for query in queries
                ]
                return PdfBenchmarkReport(
                    pdf_path=str(pdf_path),
                    size_mb=size_mb,
                    page_count=page_count,
                    extracted_chars=raw_chars,
                    extracted_est_tokens=raw_tokens,
                    index_ms=index_ms,
                    chunks_indexed=chunks_indexed,
                    embedding_status=att.embedding_status,
                    queries=query_results,
                )
        finally:
            await db_manager.dispose()


def _format_report(report: PdfBenchmarkReport, gemma_tpm_limit: int) -> str:
    lines = [
        f"=== {report.pdf_path} ===",
        (
            f"Size: {report.size_mb:.2f} MB | Pages: {report.page_count} | "
            f"Extracted: {report.extracted_chars:,} chars (~{report.extracted_est_tokens:,} tokens)"
        ),
        (
            f"Indexed: {report.chunks_indexed} chunks in {report.index_ms:.1f} ms "
            f"(embedding_status={report.embedding_status})"
        ),
    ]
    for item in report.queries:
        lines.extend(
            [
                f"\nQuery: {item.query}",
                (
                    f"  Hybrid RAG : {item.rag_context_chars:,} chars "
                    f"(~{item.rag_est_tokens:,} tokens) | retrieval={item.retrieval_ms:.1f} ms | "
                    f"fits Gemma {gemma_tpm_limit // 1000}K TPM: {item.rag_fits_gemma_16k}"
                ),
                (
                    f"  Raw FullPDF: {item.raw_pdf_chars:,} chars "
                    f"(~{item.raw_est_tokens:,} tokens) | "
                    f"token reduction={item.token_reduction_pct:.1f}% | "
                    f"fits Gemma {gemma_tpm_limit // 1000}K TPM: {item.raw_fits_gemma_16k}"
                ),
                f"  Top Pages  : {item.retrieved_pages}",
            ]
        )
        for excerpt in item.retrieved_excerpts:
            lines.append(f"    - {excerpt}")
        for live in (item.live_rag, item.live_raw):
            if live is None:
                continue
            status = (
                f"ok ttft={live.ttft_ms}ms total={live.total_ms}ms | {live.answer_excerpt}"
                if live.ok
                else f"ERROR total={live.total_ms}ms | {live.error}"
            )
            lines.append(f"  Live [{live.mode} / {live.model}]: {status}")
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Marianne Chat Hybrid RAG vs Raw Full-PDF LLM context."
    )
    parser.add_argument("pdfs", nargs="+", type=Path, help="Path(s) to PDF files to benchmark.")
    parser.add_argument(
        "--query",
        action="append",
        dest="queries",
        help=(
            "Query to benchmark (repeatable). Defaults to built-in French/English textbook queries."
        ),
    )
    parser.add_argument(
        "--top-k", type=int, default=6, help="Number of chunks retrieved (default: 6)."
    )
    parser.add_argument(
        "--gemma-tpm-limit",
        type=int,
        default=DEFAULT_GEMMA_TPM_LIMIT,
        help="Token-per-minute ceiling to compare against (default: 16000).",
    )
    parser.add_argument(
        "--use-embeddings",
        action="store_true",
        help="Call Gemini embedding API during indexing (requires GEMINI_API_KEY).",
    )
    parser.add_argument(
        "--live-llm",
        action="store_true",
        help=(
            "Also run live Gemini generation comparing RAG vs raw PDF prompts "
            "(requires GEMINI_API_KEY)."
        ),
    )
    parser.add_argument(
        "--live-model",
        default=DEFAULT_LIVE_MODEL,
        help=f"Model ID for --live-llm comparison (default: {DEFAULT_LIVE_MODEL}).",
    )
    parser.add_argument(
        "--json-out", type=Path, default=None, help="Optional JSON report output path."
    )
    return parser.parse_args(argv)


async def _main_async(args: argparse.Namespace) -> int:
    queries = list(args.queries) if args.queries else list(DEFAULT_QUERIES)
    reports: list[PdfBenchmarkReport] = []
    options = BenchmarkOptions(
        top_k=args.top_k,
        gemma_tpm_limit=args.gemma_tpm_limit,
        use_embeddings=args.use_embeddings,
        live_llm=args.live_llm,
        live_model=args.live_model,
    )
    try:
        _resolve_gemini_api_key(options)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    for pdf_path in args.pdfs:
        if not pdf_path.is_file():
            print(f"Error: PDF file not found: {pdf_path}", file=sys.stderr)
            return 1
        report = await benchmark_pdf(pdf_path, queries, options)
        reports.append(report)
        print(_format_report(report, args.gemma_tpm_limit))

    if args.json_out is not None:
        payload: list[dict[str, Any]] = [asdict(r) for r in reports]
        args.json_out.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(_main_async(_parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
