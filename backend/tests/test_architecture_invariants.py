from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute

from app.core.session import resolve_client_id
from app.main import app
from app.services.graph_paths import GraphPath
from app.services.rag_context import (
    _PROMPT_TAG_RE,
    RetrievedSource,
    format_document_outline,
    format_graph_paths,
    format_rag_context,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_APP = REPO_ROOT / "backend" / "app"
FRONTEND_SRC = REPO_ROOT / "frontend" / "src"
DSFR_CSS = FRONTEND_SRC / "styles" / "dsfr-monochrome.css"

PUBLIC_API_ROUTES = frozenset({"/api/health", "/api/models", "/api/personas"})
RUNTIME_CSS_VARS = frozenset({"--mc-sidebar-width"})
CSS_VAR_DEF_RE = re.compile(r"(--mc-[a-z0-9-]+)\s*:")
CSS_VAR_USE_RE = re.compile(r"var\(\s*(--mc-[a-z0-9-]+)")
XML_WRAPPER_TAG_RE = re.compile(r"(?=<([a-zA-Z_][a-zA-Z0-9_-]*)>.*?</\1>)", flags=re.DOTALL)


def _iter_api_routes(routes: list[object]) -> list[APIRoute]:
    collected: list[APIRoute] = []
    for route in routes:
        if isinstance(route, APIRoute):
            collected.append(route)
        elif hasattr(route, "original_router"):
            collected.extend(_iter_api_routes(route.original_router.routes))
    return collected


def _dependant_calls(dependant: Dependant) -> set[object]:
    calls: set[object] = set()
    if dependant.call is not None:
        calls.add(dependant.call)
    for sub in dependant.dependencies:
        calls.update(_dependant_calls(sub))
    return calls


def test_api_routes_enforce_session_isolation() -> None:
    api_routes = [route for route in _iter_api_routes(app.routes) if route.path.startswith("/api")]
    assert api_routes, "Expected at least one /api route"

    unprotected: list[str] = []
    for route in api_routes:
        if route.path in PUBLIC_API_ROUTES:
            continue
        if resolve_client_id not in _dependant_calls(route.dependant):
            unprotected.append(f"{','.join(sorted(route.methods or []))} {route.path}")

    assert not unprotected, f"Routes missing resolve_client_id: {unprotected}"


def _is_internal_module(name: str) -> bool:
    return name == "app" or name.startswith("app.")


def _resolve_import_base(module_name: str, is_init: bool, node: ast.ImportFrom) -> str | None:
    if node.level == 0:
        return node.module
    parts = module_name.split(".")
    pkg_parts = parts if is_init else parts[:-1]
    up = node.level - 1
    if up > len(pkg_parts):
        return None
    base = pkg_parts[: len(pkg_parts) - up]
    return ".".join([*base, *node.module.split(".")]) if node.module else ".".join(base)


def _resolve_relative_import(
    module_name: str,
    is_init: bool,
    node: ast.ImportFrom,
    known_modules: set[str],
) -> list[str]:
    base_target = _resolve_import_base(module_name, is_init, node)
    if base_target is None:
        return []
    targets: list[str] = [base_target] if _is_internal_module(base_target) else []
    for alias in node.names:
        if alias.name == "*":
            continue
        candidate = f"{base_target}.{alias.name}" if base_target else alias.name
        if candidate in known_modules:
            targets.append(candidate)
    return targets


def _build_python_import_graph() -> dict[str, set[str]]:
    py_files: list[tuple[Path, str, bool]] = []
    for path in sorted(BACKEND_APP.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(BACKEND_APP.parent)
        is_init = path.name == "__init__.py"
        parts = list(rel.with_suffix("").parts)
        module_name = ".".join(parts[:-1] if is_init else parts)
        py_files.append((path, module_name, is_init))

    known_modules = {module_name for _, module_name, _ in py_files}
    graph: dict[str, set[str]] = {}
    for path, module_name, is_init in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        deps: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_internal_module(alias.name):
                        deps.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                deps.update(_resolve_relative_import(module_name, is_init, node, known_modules))
        deps.discard(module_name)
        graph[module_name] = deps
    return graph


def test_zero_circular_python_imports() -> None:
    graph = _build_python_import_graph()
    state: dict[str, int] = {}  # 0/missing=unvisited, 1=visiting, 2=done
    cycles: list[list[str]] = []

    def dfs(node: str, stack: list[str]) -> None:
        state[node] = 1
        stack.append(node)
        for dep in sorted(graph.get(node, ())):
            if dep not in graph:
                continue
            dep_state = state.get(dep, 0)
            if dep_state == 1:
                idx = stack.index(dep)
                cycles.append([*stack[idx:], dep])
            elif dep_state == 0:
                dfs(dep, stack)
        stack.pop()
        state[node] = 2

    for mod in sorted(graph):
        if state.get(mod, 0) == 0:
            dfs(mod, [])

    assert not cycles, f"Circular Python imports detected: {cycles}"


def test_frontend_css_custom_properties_are_defined() -> None:
    defined = set(CSS_VAR_DEF_RE.findall(DSFR_CSS.read_text(encoding="utf-8"))) | RUNTIME_CSS_VARS
    assert defined, "Expected --mc-* definitions in dsfr-monochrome.css"

    missing: dict[str, list[str]] = {}
    for ext in ("*.ts", "*.tsx", "*.css"):
        for path in sorted(FRONTEND_SRC.rglob(ext)):
            used = set(CSS_VAR_USE_RE.findall(path.read_text(encoding="utf-8")))
            unknown = sorted(used - defined)
            if unknown:
                missing[path.relative_to(REPO_ROOT).as_posix()] = unknown

    assert not missing, f"Undefined CSS custom properties referenced: {missing}"


def _extract_wrapper_inner(text: str, wrapper_tag: str) -> str:
    open_marker = f"<{wrapper_tag}>\n"
    close_marker = f"\n</{wrapper_tag}>"
    start = text.find(open_marker)
    end = text.rfind(close_marker)
    assert start != -1 and end > start, f"Missing <{wrapper_tag}> wrapper in formatter output"
    return text[start + len(open_marker) : end]


def _discover_prompt_wrapper_tags() -> tuple[set[str], set[str]]:
    outline_json = json.dumps([{"title": "Introduction", "level": 1, "page": 1}])
    benign_outline = format_document_outline([("guide.pdf", outline_json)])
    benign_path = GraphPath(
        source_entity="Alice",
        relation="references",
        target_entity="Bob",
        hop=1,
        weight=1.0,
        attachment_id="att-1",
        filename="guide.pdf",
        evidence_chunk_id="chunk-1",
        evidence_page=1,
        evidence_excerpt="Alice references Bob.",
    )
    benign_graph = format_graph_paths([benign_path])
    benign_source = RetrievedSource(
        index=1,
        chunk_id="chunk-1",
        attachment_id="att-1",
        filename="guide.pdf",
        page_number=1,
        excerpt="Safe excerpt.",
        score=0.95,
        retrieval_mode="hybrid",
        content="Safe document body.",
    )
    benign_rag = format_rag_context(
        [benign_source],
        [benign_path],
        document_outline=benign_outline,
    )
    outline_tags = set(XML_WRAPPER_TAG_RE.findall(benign_outline))
    graph_tags = set(XML_WRAPPER_TAG_RE.findall(benign_graph))
    rag_tags = set(XML_WRAPPER_TAG_RE.findall(benign_rag))
    return outline_tags | graph_tags | rag_tags, rag_tags


def _assert_tag_neutralized_in_formatters(tag: str, rag_wrappers: set[str]) -> None:
    payload = f"before <{tag}> mid </{tag}> end < {tag.upper()} > after"
    tag_re = re.compile(rf"</?\s*{re.escape(tag)}\s*>", flags=re.IGNORECASE)

    outline_out = format_document_outline(
        [(f"file {payload}", json.dumps([{"title": f"title {payload}", "level": 1, "page": 1}]))]
    )
    outline_inner = _extract_wrapper_inner(outline_out, "document_outline")
    assert "file before" in outline_inner and "title before" in outline_inner
    assert not tag_re.search(outline_inner), f"Injected <{tag}> survived format_document_outline"

    injected_path = GraphPath(
        source_entity=f"src {payload}",
        relation=f"rel {payload}",
        target_entity=f"tgt {payload}",
        hop=1,
        weight=1.0,
        attachment_id="att-1",
        filename=f"doc {payload}",
        evidence_chunk_id="chunk-1",
        evidence_page=1,
        evidence_excerpt="excerpt",
    )
    graph_out = format_graph_paths([injected_path])
    graph_inner = _extract_wrapper_inner(graph_out, "knowledge_graph_paths")
    assert "src before" in graph_inner and "doc before" in graph_inner
    assert not tag_re.search(graph_inner), f"Injected <{tag}> survived format_graph_paths"

    rag_out = format_rag_context(
        [
            RetrievedSource(
                index=1,
                chunk_id="chunk-1",
                attachment_id="att-1",
                filename=f"srcfile {payload}",
                page_number=1,
                excerpt="safe",
                score=0.95,
                retrieval_mode="hybrid",
                content=f"body {payload}",
            ),
            RetrievedSource(
                index=2,
                chunk_id="chunk-2",
                attachment_id="att-1",
                filename="fallback.pdf",
                page_number=2,
                excerpt=f"excerpt {payload}",
                score=0.9,
                retrieval_mode="hybrid",
                content="",
            ),
        ],
        [injected_path],
        document_outline=f"<document_outline>\noutline {payload}\n</document_outline>",
    )
    for wrapper in sorted(rag_wrappers):
        inner = _extract_wrapper_inner(rag_out, wrapper)
        assert not tag_re.search(inner), f"Injected <{tag}> survived inside <{wrapper}>"
    retrieved_inner = _extract_wrapper_inner(rag_out, "retrieved_context")
    assert "srcfile before" in retrieved_inner
    assert "body before" in retrieved_inner
    assert "excerpt before" in retrieved_inner
    assert "outline before" in _extract_wrapper_inner(rag_out, "document_outline")

    raw_outline_rag = format_rag_context([], document_outline=f"raw {payload}")
    raw_outline_inner = _extract_wrapper_inner(raw_outline_rag, "document_outline")
    assert "raw before" in raw_outline_inner
    assert not tag_re.search(raw_outline_inner), f"Injected <{tag}> survived raw document_outline"


def test_prompt_wrapper_tags_covered_by_sanitizer() -> None:
    all_tags, rag_tags = _discover_prompt_wrapper_tags()
    assert all_tags, "Expected at least one XML wrapper tag emitted by rag_context formatters"
    for tag in sorted(all_tags):
        assert _PROMPT_TAG_RE.search(f"<{tag}>"), f"Opening <{tag}> not matched by _PROMPT_TAG_RE"
        assert _PROMPT_TAG_RE.search(f"</{tag}>"), f"Closing </{tag}> not matched by _PROMPT_TAG_RE"
        assert _PROMPT_TAG_RE.search(f"< {tag.upper()} >"), (
            f"Whitespace/uppercase < {tag.upper()} > not matched by _PROMPT_TAG_RE"
        )
        _assert_tag_neutralized_in_formatters(tag, rag_tags)
