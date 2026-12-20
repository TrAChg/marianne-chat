# Marianne Chat

A public-ready, portfolio-grade AI chatbot web application featuring a strictly **100% pure black-and-white borderless French institutional (DSFR-inspired)** interface, powered by **FastAPI**, **React 19 + Vite + TypeScript + Tailwind CSS**, and the **Google AI Studio Free Tier** with automatic multi-model fallback.

Designed so anyone (including recruiters testing directly from a CV link) can open the app and chat immediately with **zero login or account creation**, while maintaining per-visitor conversation isolation and IP-based quota protection.

---

## Design Philosophy

Marianne Chat follows a strict editorial monochrome discipline inspired by the French Design System de l'État (DSFR):

- **100% Monochrome Palette**: Pure white reading canvas (`#FFFFFF`), subtle tonal surfaces (`#F6F6F6`, `#EEEEEE`), AAA-contrast black ink (`#161616`, > 15:1 contrast), and crisp solid black (`#000000`) primary actions and active selections. Zero colored accents, zero gradients, and zero drop shadows.
- **Borderless Tonal Separation**: Layout zones (sidebar, user message blocks, composer surface, code blocks, welcome tiles) are separated through generous whitespace and neutral-gray tonal contrast instead of boxed borders.
- **Typography & Accessibility**: Marianne typography (with Inter fallback) and JetBrains Mono for code blocks, sharp institutional `0px–2px` corners, and high-contrast `2px solid #000000` keyboard focus rings (RGAA-friendly).

---

## Architecture Overview

See [docs/architecture.md](docs/architecture.md) for the full system architecture diagram, security model (zero-auth session isolation, trusted-proxy IP rate limiting, security headers), and free-tier deployment checklist.

```
marianne-chat/
├── .github/workflows/ci.yml     # GitHub Actions CI (backend uv/ruff/pytest + frontend checks/build)
├── backend/                     # Python 3.12+, uv, FastAPI, SQLAlchemy 2.0 async + aiosqlite
│   ├── app/
│   │   ├── api/routes/          # REST + SSE endpoints (meta, conversations, files, chat)
│   │   ├── core/                # Config, personas, sliding-window IP rate limiter, visitor session
│   │   ├── db/                  # Async SQLite engine & ORM models (conversations, messages, attachments)
│   │   ├── schemas/             # Pydantic request/response contracts
│   │   ├── services/            # Google GenAI streaming fallback client & file validator/extractor
│   │   └── main.py              # FastAPI application factory, security headers middleware & lifespan
│   ├── tests/                   # Offline pytest + httpx suite with mocked Gemini streaming client
│   ├── Dockerfile               # Deterministic uv-backed non-root container with healthcheck
│   ├── pyproject.toml
│   └── uv.lock                  # Locked Python dependency graph
├── frontend/                    # React 19, Vite, TypeScript, Tailwind CSS v4
│   ├── src/
│   │   ├── components/          # Sidebar, TopBar, WelcomeScreen, MessageList, MessageItem, MarkdownRenderer, Composer
│   │   ├── hooks/               # useChatSession (SSE streaming, AbortController, optimistic updates)
│   │   ├── lib/                 # API client, SSE parser, localStorage X-Client-ID, date grouping
│   │   ├── styles/              # dsfr-monochrome.css design system
│   │   └── test/                # Vitest + Testing Library test suite
│   ├── Dockerfile               # Multi-stage build + SSE-friendly nginx /api proxy
│   ├── nginx.conf
│   └── vercel.json              # Vercel SPA rewrites & security headers
├── docs/
│   └── architecture.md          # Mermaid architecture diagram, security model & deployment checklist
├── Makefile                     # Root shortcuts (install, dev-backend, dev-frontend, test, lint, docker-up)
├── render.yaml                  # 1-click Render Blueprint (free Docker web service)
└── docker-compose.yml           # Single-command local stack
```

### Core Capabilities

- **Real-time SSE Streaming & Cancellation**: Token-by-token `text/event-stream` responses with `AbortController` stop button and partial response preservation.
- **Rich Editorial Rendering**: GitHub Flavored Markdown (`remark-gfm`), borderless tonal tables, LaTeX math (`remark-math` + `rehype-katex`), and monochrome code blocks with 1-click Copy.
- **Multi-Conversation Workspace**: Collapsible sidebar with live title & message search, date grouping (`Today`, `Previous 7 days`, `Older`), automatic 3–6 word title generation, inline rename, delete, message edit (truncates and re-runs), and assistant regenerate.
- **Multimodal & Document Q&A**: Drag-and-drop or click upload for images (`PNG`, `JPEG`, `WEBP`) and documents (`PDF`, `TXT`, `MD`) with magic-byte validation, size caps, native multimodal byte streaming for Gemini models, and automatic `pypdf` text extraction fallback when switching to text-only Gemma models.
- **Personas & Custom System Prompts**: Four built-in French/English personas (*Assistant Général*, *Ingénieur IA & Code*, *Rédaction Académique & Administrative*, *Analyse de Documents*) plus a per-conversation custom system prompt drawer.
- **Zero-Account Multi-Visitor Separation**: Each browser generates a persistent anonymous UUID (`localStorage`, sent via `X-Client-ID` and mirrored to an `HttpOnly; SameSite=Lax` cookie); when neither `X-Client-ID` nor an existing session cookie is present (such as raw API clients), the backend generates a random UUID and persists it via an `HttpOnly; SameSite=Lax` cookie. Two visitors on the same office Wi-Fi never see each other's conversations, while a sliding-window IP rate limiter (with opt-in `TRUST_PROXY_HEADERS` / `TRUSTED_PROXY_HOPS` support for reverse proxies) protects free-tier quotas (`HTTP 429` + `Retry-After`).

---

## Free-Tier Model Fallback Chain

When a selected or primary model returns `429` (quota), `503` / `5xx`, `404`, or exceeds the first-token timeout, Marianne Chat automatically fails over to the next model before streaming begins and displays a monochrome fallback indicator in the top bar:

| Priority | Model ID | Tier | Free-Tier Quota | Multimodal | Role |
| :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | `gemini-3.5-flash-lite` | Balanced (Default) | 500 RPD · 250K TPM | Yes | Primary default model |
| 2 | `gemini-3.1-flash-lite` | Balanced | 500 RPD · 250K TPM | Yes | Multimodal fallback 1 |
| 3 | `gemma-4-31b-it` | Open | 14.4K RPD · 30 RPM | Text fallback (`pypdf`) | High-availability fallback 2 |
| 4 | `gemma-4-26b-a4b-it` | Open | 14.4K RPD · 30 RPM | Text fallback (`pypdf`) | High-availability fallback 3 |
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

Available `Makefile` targets: `make install`, `make dev-backend`, `make dev-frontend`, `make test`, `make lint`, and `make docker-up`.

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

All automated tests run completely offline without requiring a live `GEMINI_API_KEY` and are enforced on every pull request by [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

```bash
# Run everything via Makefile
make lint
make test

# Or individually:
cd backend && uv run --extra dev --frozen ruff check . && uv run --extra dev --frozen pytest -v
cd frontend && npm run typecheck && npm run lint && npm run test && npm run build
```

---

## Deployment Guide (Render + Vercel)

For the full production checklist and security model, see [docs/architecture.md](docs/architecture.md).

### Backend on Render (1-Click Blueprint)

1. In Render, choose **New -> Blueprint** and connect this repository. Render automatically detects [`render.yaml`](render.yaml) (`runtime: docker`, `backend/Dockerfile`, `plan: free`, `/api/health` health check, `TRUST_PROXY_HEADERS=true`, `TRUSTED_PROXY_HOPS=2`).
2. Set the two secret/environment values prompted by the Blueprint:
   - `GEMINI_API_KEY`: your Google AI Studio API key
   - `CORS_ORIGINS`: your Vercel frontend URL (e.g. `https://marianne-chat.vercel.app`)
3. Deploy and copy your Render URL (e.g. `https://marianne-chat-api.onrender.com`). During M3 smoke testing on your live Render service, verify the actual `X-Forwarded-For` hop count and adjust `TRUSTED_PROXY_HOPS` if your edge path differs.

### Frontend on Vercel

1. Import the repository in Vercel and set Root Directory to `frontend` (Framework Preset: **Vite**). [`frontend/vercel.json`](frontend/vercel.json) automatically provides SPA fallback rewrites and HTTP security headers.
2. Set Environment Variable:
   - `VITE_API_BASE_URL`: your Render backend URL (e.g. `https://marianne-chat-api.onrender.com`, no trailing slash).
3. Deploy and ensure `CORS_ORIGINS` on Render matches your live Vercel URL. Visitors can open the Vercel URL and start chatting immediately with zero signup.
