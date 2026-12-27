# Marianne Chat

**Live Demo:** [marianne-chat.vercel.app](https://marianne-chat.vercel.app/) — zero login required (backend hosted on Render Free Tier; first request after idle may take ~30–60s to wake up).

A public-ready, portfolio-grade AI chatbot web application featuring a strictly **100% pure black-and-white borderless French institutional (DSFR-inspired)** interface, powered by **FastAPI**, **React 19 + Vite + TypeScript + Tailwind CSS**, and the **Google AI Studio Free Tier** with automatic multi-model fallback.

Designed so anyone (including recruiters testing directly from a CV link) can open the app and chat immediately with **zero login or account creation**, while maintaining per-visitor conversation isolation and IP-based quota protection.

---

## Design Philosophy

Marianne Chat follows a strict editorial monochrome discipline inspired by the French Design System de l'État (DSFR):

- **100% Monochrome Light & Dark Palette**: Pure white Light canvas (`#FFFFFF`, tonal surfaces `#F6F6F6`/`#EEEEEE`, AAA ink `#161616` > 15:1 contrast, `#000000` actions) and pure black Dark canvas (`#0B0B0B`, tonal surfaces `#161616`/`#222222`, ink `#F5F5F5`, `#FFFFFF` actions), switched via a top-bar toggle persisted in `localStorage` (`marianne_theme`) with `prefers-color-scheme` detection. Zero colored accents, zero gradients, and zero drop shadows.
- **Borderless Tonal Separation**: Layout zones (sidebar, user message blocks, composer surface, code blocks, welcome tiles) are separated through generous whitespace and neutral-gray tonal contrast instead of boxed borders.
- **Typography & Accessibility**: Bundled official French Government **Marianne** `.woff2` fonts (`@gouvfr/dsfr`, with Inter fallback) and JetBrains Mono for code blocks, sharp institutional `0px–2px` corners, and high-contrast `2px solid` keyboard focus rings (`#000000` in light mode, `#FFFFFF` in dark mode; RGAA-friendly).

---

## Architecture Overview

See [docs/architecture.md](docs/architecture.md) for the full system architecture diagram, Unified Multimodal RAG + Graph pipeline, security model (zero-auth session isolation, trusted-proxy IP rate limiting, security headers), and free-tier deployment checklist.

```
marianne-chat/
├── .aislop/config.yml           # Code quality gate threshold (aislop >= 95)
├── .github/workflows/ci.yml     # GitHub Actions CI (repo-map check, backend uv/ruff/import-linter/mypy/pytest, frontend checks/build, aislop gate)
├── backend/                     # Python 3.12+, uv, FastAPI, SQLAlchemy 2.0 async + aiosqlite
│   ├── app/
│   │   ├── api/routes/          # REST + SSE endpoints (meta, conversations, files, knowledge, chat)
│   │   ├── core/                # Config, personas, sliding-window IP rate limiter, visitor session
│   │   ├── db/                  # Async SQLite engine, startup migrations & ORM models (conversations, messages, attachments, document_chunks + FTS5, graph_entities, graph_edges)
│   │   ├── schemas/             # Pydantic request/response contracts
│   │   ├── services/            # Google GenAI streaming fallback client, SSE chat stream orchestration, file validator/extractor, Unified Multimodal RAG + Graph & Visual PDF Grounding services
│   │   └── main.py              # FastAPI application factory, security headers middleware & lifespan
│   ├── .importlinter            # Layer boundary contract (api -> services -> db -> schemas -> core)
│   ├── scripts/                 # Reproducible benchmarks (benchmark_rag_vs_llm.py, benchmark_rag_vs_graphrag.py)
│   ├── tests/                   # Offline pytest + httpx suite (including architectural invariant checks)
│   ├── Dockerfile               # Deterministic uv-backed non-root container with healthcheck
│   ├── pyproject.toml
│   └── uv.lock                  # Locked Python dependency graph
├── frontend/                    # React 19, Vite, TypeScript, Tailwind CSS v4
│   ├── src/
│   │   ├── components/          # Sidebar, KnowledgeBasePanel, TopBar, WelcomeScreen, MessageList, MessageItem, SourceCitations, MarkdownRenderer, Composer, AttachmentChip, AttachmentPreviewModal
│   │   ├── hooks/               # useChatSession (composed with useChatStreaming, useConversationActions, useBackendWakeup, streamHelpers), useKnowledgeBase, useTheme
│   │   ├── lib/                 # API client, SSE parser, X-Client-ID, date grouping, knowledge helpers, Markdown export, theme persistence
│   │   ├── styles/              # dsfr-monochrome.css (Marianne fonts, Light/Dark tokens, @media print layout)
│   │   └── test/                # Vitest + Testing Library test suite
│   ├── Dockerfile               # Multi-stage build + SSE-friendly nginx /api proxy
│   ├── nginx.conf
│   └── vercel.json              # Vercel SPA rewrites & security headers
├── docs/
│   ├── architecture.md          # Mermaid architecture diagram, security model & deployment checklist
│   └── repo-map.md              # Auto-generated AST repository map (enforced via scripts/gen_repo_map.py --check)
├── scripts/
│   └── gen_repo_map.py          # Zero-token AST RepoMap generator & CI staleness check
├── Makefile                     # Root shortcuts (install, dev-backend, dev-frontend, test, lint, repo-map, docker-up)
├── render.yaml                  # 1-click Render Blueprint (free Docker web service)
└── docker-compose.yml           # Single-command local stack
```

### Core Capabilities

- **Real-time SSE Streaming, Cancellation & Telemetry**: Token-by-token `text/event-stream` responses with `AbortController` stop button, partial response preservation, and discreet per-message model (or fallback) and client-measured first-token latency (TTFT) metadata.
- **Rich Editorial Rendering**: GitHub Flavored Markdown (`remark-gfm`), borderless tonal tables, LaTeX math (`remark-math` + `rehype-katex`), and monochrome code blocks with 1-click Copy.
- **Multi-Conversation Workspace & Keyboard Shortcuts**: Collapsible sidebar with live title & message search (`Ctrl/Cmd+K` focuses and opens search, `Esc` closes the attachment preview modal, prompt drawer, or mobile sidebar), date grouping (`Today`, `Previous 7 days`, `Older`), automatic 3–6 word title generation, inline rename, delete, message edit (truncates and re-runs), and assistant regenerate.
- **1-Click Conversation Export & Monochrome Print/PDF**: Export conversations as Markdown (`.md`) files including metadata, attachments, and model/TTFT telemetry, or print/save clean multi-page monochrome PDFs (`@media print` forces light monochrome palette and hides interactive chrome).
- **Graceful Free-Tier Cold-Start Recovery**: Displays an unobtrusive server wake-up indicator (`Réveil du serveur…`) with automatic `/api/health` retries (and manual retry fallback) instead of raw connection errors during free-tier backend spin-up.
- **Multimodal & Document Q&A with Monochrome Preview**: Drag-and-drop or click upload for images (`PNG`, `JPEG`, `WEBP`) and documents (`PDF`, `TXT`, `MD`) with magic-byte validation, size caps, per-session inline previewing (image thumbnails, fullscreen monochrome lightbox, PDF/text viewer with download/open-in-new-tab and extracted-text fallback if ephemeral disk storage expires), native multimodal byte streaming for Gemini models, and automatic `PyMuPDF` text extraction fallback when switching to text-only Gemma models.
- **Unified Multimodal RAG + Graph & Session Knowledge Base**: Collapsible **Base documentaire** sidebar panel for managing session-scoped `PDF`/`TXT`/`MD` documents (upload, delete, inline preview, chunk count & `Hybride`/`Hybride (partiel)`/`BM25`/`Non indexé` index badges) plus a 1-click **Charger un document de démo** loader so visitors can test retrieval immediately. Includes a monochrome top-bar 2-mode toggle (**Sans RAG** / **RAG + Graph**) persisted in `localStorage` (`marianne_retrieval_mode`, mirrored to `marianne_use_rag`, defaulting to `RAG + Graph`): code-aware `1600`/`240` chunking feeds SQLite FTS5 BM25 + `gemini-embedding-001` Reciprocal Rank Fusion (`RAG_TOP_K=10`) with a `24K + 8K` (`32K` total) dual context budget, 1–2 hop & hierarchical structural graph traversal, and **Visual PDF Grounding** (rendering relevant PDF pages up to `1600px` for multimodal Gemini models and surfacing a monochrome `Vision PDF · p. …` badge). Below assistant replies, clickable monochrome `[1]` `[2]` source citation chips (with `Pont graphe` badges for graph-discovered chunks and `.md` export support) reveal retrieved excerpts and open the full document in the preview modal, paired with a collapsible monochrome **Relations du graphe** path viewer (see [docs/architecture.md](docs/architecture.md)).
- **Personas & Custom System Prompts**: Four built-in French/English personas (*Assistant Général*, *Ingénieur IA & Code*, *Rédaction Académique & Administrative*, *Analyse de Documents*) plus a per-conversation custom system prompt drawer.
- **Zero-Account Multi-Visitor Separation**: Each browser generates a persistent anonymous UUID (`localStorage`, sent via `X-Client-ID` and mirrored to an `HttpOnly; SameSite=Lax` cookie); when neither `X-Client-ID` nor an existing session cookie is present (such as raw API clients), the backend generates a random UUID and persists it via an `HttpOnly; SameSite=Lax` cookie. Two visitors on the same office Wi-Fi never see each other's conversations, files, or knowledge base documents, while a sliding-window IP rate limiter (with opt-in `TRUST_PROXY_HEADERS` / `TRUSTED_PROXY_HOPS` support for reverse proxies) protects free-tier quotas (`HTTP 429` + `Retry-After`).

---

## Free-Tier Model Fallback Chain

When a selected or primary model returns `429` (quota), `503` / `5xx`, `404`, or exceeds the first-token timeout, Marianne Chat automatically fails over to the next model before streaming begins and displays a monochrome fallback indicator in the top bar:

| Priority | Model ID | Tier | Free-Tier Quota | Multimodal | Role |
| :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | `gemini-3.5-flash-lite` | Balanced (Default) | 500 RPD · 250K TPM | Yes | Primary default model |
| 2 | `gemini-3.1-flash-lite` | Balanced | 500 RPD · 250K TPM | Yes | Multimodal fallback 1 |
| 3 | `gemma-4-31b-it` | Open | 14.4K RPD · 30 RPM | Text fallback (`PyMuPDF`) | High-availability fallback 2 |
| 4 | `gemma-4-26b-a4b-it` | Open | 14.4K RPD · 30 RPM | Text fallback (`PyMuPDF`) | High-availability fallback 3 |
| Optional | `gemini-3.8-flash` | Flagship | 20 RPD · 250K TPM | Yes | Selectable; falls back into chain 1–4 |
| Optional | `gemini-4-hydrogen` | Flagship | 20 RPD · 250K TPM | Yes | Selectable; falls back into chain 1–4 |

---

## Local Development

### Prerequisites

- Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)
- Node.js 22+ and npm
- A free Google AI Studio API key from [aistudio.google.com/apikey](https://aistudio.google.com/apikey)

### Quick Start (`Makefile`)

```bash
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env
# Edit backend/.env and set GEMINI_API_KEY=<your-key>

make install        # Sync backend (uv.lock) and frontend (npm ci)
make dev-backend    # FastAPI on http://127.0.0.1:8000 (auto-reload)
make dev-frontend   # Vite on http://localhost:5173 (in a second terminal)
```

Available `Makefile` targets: `make install`, `make dev-backend`, `make dev-frontend`, `make test`, `make lint`, `make repo-map`, and `make docker-up`.

### 1. Backend (`uv`)

```bash
cd backend
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your-key>

uv sync --extra dev --locked
uv run --frozen uvicorn app.main:app --reload --port 8000
```

### 2. Frontend

```bash
cd frontend
cp .env.example .env
npm ci
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). Vite proxies `/api/*` directly to `http://127.0.0.1:8000`.

### 3. Single-Command Docker Compose

```bash
GEMINI_API_KEY=your-google-ai-studio-api-key make docker-up
```

Open [http://localhost:8080](http://localhost:8080).

---

## Testing & Verification

All automated checks and tests run completely offline without requiring a live `GEMINI_API_KEY` and are enforced on every pull request by [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (alongside the `aislop` quality gate configured in [`.aislop/config.yml`](.aislop/config.yml)):

```bash
# Run everything via Makefile
make lint
make test

# Or individually:
python3 scripts/gen_repo_map.py --check
cd backend && uv run --extra dev --frozen ruff format --check . ../scripts && uv run --extra dev --frozen ruff check . ../scripts && uv run --extra dev --frozen mypy app && uv run --extra dev --frozen lint-imports && uv run --extra dev --frozen pytest -v
cd frontend && npm run typecheck && npm run lint && npm run test && npm run build
npx --yes aislop@0.25.1 ci --human
```

---

## Deployment (Render + Vercel)

Marianne Chat includes free-tier deployment configs for the Docker-backed FastAPI backend ([`render.yaml`](render.yaml)) and the React SPA frontend ([`frontend/vercel.json`](frontend/vercel.json)).

For the step-by-step Render Blueprint, Vercel, CORS, and proxy-hop verification checklist, see [docs/architecture.md](docs/architecture.md).
