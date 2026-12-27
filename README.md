# Marianne Chat

<p align="center">
  <strong>Zero-login AI chat and multimodal document workspace with a strict monochrome DSFR interface, Unified RAG + Graph retrieval, and automatic Google AI Studio model failover.</strong>
</p>

<p align="center">
  <a href="https://github.com/TrAChg/marianne-chat/actions/workflows/ci.yml"><img src="https://github.com/TrAChg/marianne-chat/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://marianne-chat.vercel.app/"><img src="https://img.shields.io/badge/demo-marianne--chat.vercel.app-000000" alt="Live Demo"></a>
  <a href="backend/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-000000" alt="Python 3.12+"></a>
  <a href="frontend/package.json"><img src="https://img.shields.io/badge/react-19-000000" alt="React 19"></a>
</p>

<p align="center">
  <a href="https://marianne-chat.vercel.app/">Live Demo</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/repo-map.md">Repo Map</a>
</p>

<p align="center">
  <img src="docs/assets/hero.png" alt="Marianne Chat monochrome DSFR interface" width="760">
</p>

## Quick Start

Requires Python 3.12+, [`uv`](https://docs.astral.sh/uv/), Node.js 22+, and a free key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env
# Set GEMINI_API_KEY=<your-key> in backend/.env

cd backend && uv sync --extra dev --locked && cd ..
cd frontend && npm ci && cd ..

make dev-backend   # FastAPI on http://127.0.0.1:8000
make dev-frontend  # Vite on http://localhost:5173 (in a second terminal)
```

Or run the full stack in one command with Docker Compose:

```bash
GEMINI_API_KEY=<your-key> make docker-up
```

## What It Does

- **Sub-second PDF extraction** — Parses 1,200+ page PDFs in under 1s with `PyMuPDF` and extracts native document outlines alongside text.
- **Unified `RAG + Graph` retrieval** — Combines code-aware `1600`/`240` chunking, SQLite FTS5 BM25 + `gemini-embedding-001` RRF, and 1–2 hop + structural graph traversal within a `24K + 8K` (`32K`) dual context budget.
- **On-demand Visual PDF Grounding** — Renders cited PDF pages (up to `1600px`) for multimodal Gemini models on visual queries and surfaces `Vision PDF` page badges.
- **Interactive SVG Node-Link graph** — Inspect retrieved entity/chapter paths directly under assistant replies alongside clickable `[1]` `[2]` source citations and excerpt previews.
- **DSFR monochrome borderless UI** — Pure light/dark monochrome palette using `@gouvfr/dsfr` Marianne typography, zero colored accents, Markdown/KaTeX rendering, `.md` export, and print-ready PDF styling.
- **Static architectural guardrails** — Enforces clean layer boundaries (`api -> services -> db -> schemas -> core`) via `import-linter`, `mypy`, `ruff`, `test_architecture_invariants.py`, and AST `docs/repo-map.md` drift checks.

## Development

All backend and frontend tests run offline without a `GEMINI_API_KEY`.

```bash
make repo-map   # Regenerate docs/repo-map.md from AST
make lint       # repo-map --check, ruff, mypy, lint-imports, tsc, eslint
make test       # backend pytest + frontend vitest
```

For the full system diagram, model fallback chain, and Render + Vercel deployment checklist, see [docs/architecture.md](docs/architecture.md).

## License

MIT
