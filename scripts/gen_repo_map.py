from __future__ import annotations

import argparse
import ast
import posixpath
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND_APP = ROOT / "backend" / "app"
FRONTEND_SRC = ROOT / "frontend" / "src"
REPO_MAP_PATH = ROOT / "docs" / "repo-map.md"

TS_SIDE_EFFECT_IMPORT_RE = re.compile(
    r"""^\s*import\s+["'](\.[^"']+)["']\s*;?""",
    re.MULTILINE,
)
TS_FROM_IMPORT_RE = re.compile(
    r"""^\s*import\s+(?:type\s+)?[^;"']+?\s+from\s+["'](\.[^"']+)["']""",
    re.MULTILINE,
)
TS_EXPORT_RE = re.compile(
    r"""^\s*export\s+(?:default\s+)?(?:async\s+)?(?:function|const|let|class|interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)""",
    re.MULTILINE,
)
TS_REEXPORT_RE = re.compile(
    r"""^\s*export\s+(?:type\s+)?\{([^}]+)\}""",
    re.MULTILINE,
)


def _resolve_python_import(module_name: str, is_init: bool, node: ast.ImportFrom) -> list[str]:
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


def _extract_python_file(path: Path) -> tuple[list[str], list[str]]:
    rel = path.relative_to(BACKEND_APP.parent)
    is_init = path.name == "__init__.py"
    parts = list(rel.with_suffix("").parts)
    module_name = ".".join(parts[:-1] if is_init else parts)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    symbols: list[str] = []
    imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            if not node.name.startswith("_"):
                suffix = "()" if not isinstance(node, ast.ClassDef) else ""
                symbols.append(f"{node.name}{suffix}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "app" or alias.name.startswith("app."):
                    imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            imports.update(_resolve_python_import(module_name, is_init, node))

    return symbols, sorted(imports)


def _resolve_ts_import(file_rel: Path, spec: str) -> str:
    joined = posixpath.normpath(posixpath.join(file_rel.parent.as_posix(), spec))
    for ext in (".ts", ".tsx"):
        if joined.endswith(ext):
            joined = joined[: -len(ext)]
            break
    return joined


def _extract_ts_file(path: Path) -> tuple[list[str], list[str]]:
    rel = path.relative_to(FRONTEND_SRC)
    text = path.read_text(encoding="utf-8")

    symbols: list[str] = []
    seen_symbols: set[str] = set()
    for match in TS_EXPORT_RE.finditer(text):
        name = match.group(1)
        if name not in seen_symbols:
            seen_symbols.add(name)
            symbols.append(name)
    for match in TS_REEXPORT_RE.finditer(text):
        for item in match.group(1).split(","):
            name = item.strip().split(" as ")[-1].strip()
            if name and name not in seen_symbols:
                seen_symbols.add(name)
                symbols.append(name)

    imports: set[str] = set()
    for pattern in (TS_SIDE_EFFECT_IMPORT_RE, TS_FROM_IMPORT_RE):
        for match in pattern.finditer(text):
            imports.add(_resolve_ts_import(rel, match.group(1)))

    return symbols, sorted(imports)


def _format_entries(entries: list[tuple[str, list[str], list[str]]]) -> list[str]:
    lines: list[str] = []
    for rel_path, symbols, imports in entries:
        sym_part = ", ".join(symbols) if symbols else "—"
        imp_part = f" <- {', '.join(imports)}" if imports else ""
        lines.append(f"- `{rel_path}`: {sym_part}{imp_part}")
    return lines


def generate_repo_map() -> str:
    py_entries: list[tuple[str, list[str], list[str]]] = []
    for path in sorted(BACKEND_APP.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        symbols, imports = _extract_python_file(path)
        if path.name == "__init__.py" and not symbols and not imports:
            continue
        py_entries.append((path.relative_to(ROOT).as_posix(), symbols, imports))

    ts_entries: list[tuple[str, list[str], list[str]]] = []
    for path in sorted(FRONTEND_SRC.rglob("*.ts*")):
        if "test" in path.relative_to(FRONTEND_SRC).parts:
            continue
        if path.suffix not in {".ts", ".tsx"} or path.name.endswith(".d.ts"):
            continue
        symbols, imports = _extract_ts_file(path)
        ts_entries.append((path.relative_to(ROOT).as_posix(), symbols, imports))

    lines = [
        "# Marianne Chat — Repository Map",
        "",
        "<!-- Generated by `python3 scripts/gen_repo_map.py`. Do not edit manually. -->",
        "",
        "## Backend (`backend/app/`)",
        "",
        *_format_entries(py_entries),
        "",
        "## Frontend (`frontend/src/`)",
        "",
        *_format_entries(ts_entries),
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify docs/repo-map.md.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if docs/repo-map.md is missing or out of date.",
    )
    args = parser.parse_args()

    rendered = generate_repo_map()
    if args.check:
        if not REPO_MAP_PATH.exists():
            sys.stderr.write(f"Missing {REPO_MAP_PATH.relative_to(ROOT)}.\n")
            return 1
        current = REPO_MAP_PATH.read_text(encoding="utf-8")
        if current != rendered:
            rel_map = REPO_MAP_PATH.relative_to(ROOT)
            sys.stderr.write(f"{rel_map} is stale. Run `python3 scripts/gen_repo_map.py`.\n")
            return 1
        return 0

    REPO_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPO_MAP_PATH.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
