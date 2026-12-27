from __future__ import annotations

import ast
import re
from pathlib import Path

from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute

from app.core.session import resolve_client_id
from app.main import app
from app.services.rag_context import _PROMPT_TAG_RE

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_APP = REPO_ROOT / "backend" / "app"
FRONTEND_SRC = REPO_ROOT / "frontend" / "src"
DSFR_CSS = FRONTEND_SRC / "styles" / "dsfr-monochrome.css"

PUBLIC_API_ROUTES = frozenset({"/api/health", "/api/models", "/api/personas"})
RUNTIME_CSS_VARS = frozenset({"--mc-sidebar-width"})
CSS_VAR_DEF_RE = re.compile(r"(--mc-[a-z0-9-]+)\s*:")
CSS_VAR_USE_RE = re.compile(r"var\(\s*(--mc-[a-z0-9-]+)")
PROMPT_WRAPPER_TAGS = ("retrieved_context", "knowledge_graph_paths", "document_outline")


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


def _resolve_relative_import(module_name: str, is_init: bool, node: ast.ImportFrom) -> list[str]:
    if node.level == 0:
        if node.module and (node.module == "app" or node.module.startswith("app.")):
            return [node.module]
        return []
    parts = module_name.split(".")
    pkg_parts = parts if is_init else parts[:-1]
    up = node.level - 1
    if up > len(pkg_parts):
        return []
    base = pkg_parts[: len(pkg_parts) - up]
    if node.module:
        target = ".".join([*base, *node.module.split(".")])
        return [target] if target == "app" or target.startswith("app.") else []
    targets: list[str] = []
    for alias in node.names:
        target = ".".join([*base, alias.name])
        if target == "app" or target.startswith("app."):
            targets.append(target)
    return targets


def _build_python_import_graph() -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {}
    for path in sorted(BACKEND_APP.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(BACKEND_APP.parent)
        is_init = path.name == "__init__.py"
        parts = list(rel.with_suffix("").parts)
        module_name = ".".join(parts[:-1] if is_init else parts)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        deps: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "app" or alias.name.startswith("app."):
                        deps.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                deps.update(_resolve_relative_import(module_name, is_init, node))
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


def test_prompt_wrapper_tags_covered_by_sanitizer() -> None:
    for tag in PROMPT_WRAPPER_TAGS:
        assert _PROMPT_TAG_RE.search(f"<{tag}>"), f"Opening <{tag}> not matched by _PROMPT_TAG_RE"
        assert _PROMPT_TAG_RE.search(f"</{tag}>"), f"Closing </{tag}> not matched by _PROMPT_TAG_RE"
        assert _PROMPT_TAG_RE.search(f"< {tag.upper()} >"), (
            f"Whitespace/uppercase < {tag.upper()} > not matched by _PROMPT_TAG_RE"
        )
