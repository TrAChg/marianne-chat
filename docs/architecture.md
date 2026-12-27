# Marianne Chat — System Architecture & Deployment

Marianne Chat is a zero-login, public-portfolio AI chat application built with a **React 19 + Vite + TypeScript** frontend (hosted on **Vercel**) and a **FastAPI + SQLAlchemy 2.0 async** backend (containerized with `uv` and hosted on **Render**), backed by **SQLite** and the **Google AI Studio Free Tier** with automatic multi-model failover.

---

## 1. System Architecture

```mermaid
flowchart LR
    Browser["Browser (React 19 SPA)"]

    subgraph Vercel["Vercel (Static Edge)"]
        SPA["Vite Bundle + vercel.json<br/>SPA Rewrites & Security Headers"]
    end

    subgraph Render["Render (Docker Free Web Service)"]
        Proxy["Render Reverse Proxy<br/>TLS + X-Forwarded-For"]
        subgraph API["FastAPI Backend (uv + Python 3.12)"]
            MW["SecurityHeadersMiddleware + CORS"]
            Session["Zero-Auth Session<br/>X-Client-ID / HttpOnly Cookie"]
            RL["Sliding-Window IP Rate Limiter<br/>(Trusted Proxy Hops)"]
            Routes["REST + SSE Endpoints<br/>/api/health, /api/models, /api/personas,<br/>/api/conversations, /api/files, /api/knowledge"]
            Files["File Processor<br/>Magic-Byte Check + PyMuPDF"]
            RAG["Unified Multimodal RAG + Graph Engine<br/>FTS5 BM25 + Embeddings + RRF + Graph + Visual PDF"]
            LLM["LLM Fallback Client<br/>google-genai Async Streaming"]
        end
        DB[("SQLite (aiosqlite)<br/>Conversations, Messages, Attachments,<br/>DocumentChunks + FTS5, GraphEntities & GraphEdges")]
    end

    subgraph GoogleAI["Google AI Studio Free Tier"]
        M1["1. gemini-3.5-flash-lite<br/>(Multimodal Default)"]
        M2["2. gemini-3.1-flash-lite<br/>(Multimodal Fallback)"]
        M3["3. gemma-4-31b-it<br/>(High-Quota Text Fallback)"]
        M4["4. gemma-4-26b-a4b-it<br/>(Lightweight Text Fallback)"]
        EMB["gemini-embedding-001<br/>(768-dim, BM25 Fallback)"]
        M1 -. "429 / 5xx / timeout" .-> M2
        M2 -. "429 / 5xx / timeout" .-> M3
        M3 -. "429 / 5xx / timeout" .-> M4
    end

    Browser -- "HTTPS (static assets)" --> SPA
    Browser -- "HTTPS REST & SSE<br/>X-Client-ID" --> Proxy
    Proxy --> MW --> Routes
    Routes --- Session
    Routes --- RL
    Routes --- Files
    Routes --- RAG
    Routes --> DB
    RAG --> DB
    RAG -- "Embeddings API" --> EMB
    Routes --> LLM
    LLM -- "Streaming API" --> M1
```

### Key Architectural Choices

- **Deterministic Python Packaging (`uv`)**: Dependencies are locked in `backend/uv.lock` and installed identically across local development, GitHub Actions CI, and the `backend/Dockerfile` (`uv sync --frozen --no-dev`), eliminating drift between environments.
- **Pure ASGI Security Headers**: `SecurityHeadersMiddleware` in `backend/app/main.py` operates directly on ASGI `http.response.start` messages instead of Starlette's `BaseHTTPMiddleware`, guaranteeing zero buffering overhead for `text/event-stream` SSE responses while attaching `X-Content-Type-Options`, `Referrer-Policy`, `X-Frame-Options`, and `Permissions-Policy` to every response (including errors and CORS preflights).
- **Automatic Free-Tier Failover**: Before the first token is emitted, `LLMService` catches `429` quota exhaustion, `5xx` upstream errors, `404` model unavailability, and first-token timeouts, transparently stepping down the fallback chain (`gemini-3.5-flash-lite` -> `gemini-3.1-flash-lite` -> `gemma-4-31b-it` -> `gemma-4-26b-a4b-it`). When falling back to text-only Gemma models, uploaded PDFs/documents are automatically supplied via `PyMuPDF`-extracted text.
- **Unified Multimodal RAG + Graph (`SQLite FTS5` + `gemini-embedding-001` + RRF + Structural & 1–2 Hop Graph + Visual PDF Grounding)**: Both session-scoped Knowledge Base documents (`/api/knowledge`, including an idempotent 1-click French demo document at `POST /api/knowledge/demo`) and chat-attached `PDF`/`TXT`/`MD` files have text and outlines extracted (using `PyMuPDF` text and `doc.get_toc()` bookmarks for PDFs, with heading-based outline extraction for bookmarkless PDFs and Markdown/text documents, persisted in `attachments.outline_json` up to `250` level-prioritized entries), split into code-aware, page-aware chunks (`1600` chars, `240` overlap, preserving fenced code blocks and capped at `RAG_MAX_CHUNKS_PER_DOC=4000`), indexed into SQLite FTS5 (`document_chunks_fts` with `unicode61 remove_diacritics 2`) for accent-insensitive BM25 search, embedded with `gemini-embedding-001` (`768`-dim L2-normalized `float32` blobs via Python's stdlib `array('f')`, avoiding NumPy to stay within Render Free Tier's 512 MB RAM), and indexed into `graph_entities` and `graph_edges` via both a zero-LLM entity-relation extractor (skipping Table of Contents chunks, capped at `250` entities and `800` edges per document) and a hierarchical outline graph builder (`part` -> `chapter` -> `section` `contains` edges plus cross-part/cross-chapter `builds_on` / `connects_to` macro links from shared domain concepts, capped at `120` structural nodes and `200` structural edges including up to `40` macro links). Embedding calls are token-budgeted and preserve partial vectors (`partial`) or fall back to `bm25_only` if the embedding API quota is exhausted. At query time (controlled via the monochrome **Sans RAG** / **RAG + Graph** top-bar toggle, `retrieval_mode: "off" | "graphrag"`, default `"graphrag"`, normalizing legacy `"rag"` in `localStorage` while the backend API still accepts `"rag"` for hybrid-only retrieval), a multilingual intent router (`query_intent.py`, supporting English, French, and Vietnamese) skips RAG retrieval on pure chit-chat and UI-meta turns and distinguishes global overview queries from local questions: global queries inject a bounded `<document_outline>` block (up to `5000` chars, prioritized by heading level), sample chunks evenly across scoped documents (`retrieval_mode="global_overview"`), and surface a macro `builds_on` / `connects_to` / `contains` graph across parts/chapters; local queries fuse dense cosine and BM25/fuzzy rankings with Reciprocal Rank Fusion (`1 / (60 + rank)`, top `RAG_TOP_K=10`) with Table of Contents down-ranking and neighbor expansion, traverse matched query and anchor-chunk seed entities (up to `8`) across 1–2 hops in `graph_edges` augmented with containing parent structural paths (`contains`) to surface up to `16` ranked paths and append up to `3` unseen bridge chunks (`retrieval_mode="graph_bridge"`), and enforce a dual `24,000` + `8,000` (`32,000` total) character budget (`DETAIL_CONTEXT_BUDGET_CHARS` + `GRAPH_SUPPLEMENT_BUDGET_CHARS`). For multimodal Gemini models, `visual_grounding.py` renders up to `MAX_VISUAL_PAGE_DIM=1600`px page images from cited/visual PDF pages and attaches them to the prompt while surfacing a `Vision PDF` badge in `SourceCitations`. Retrieved `sources` and `graph_paths` are streamed via an SSE `sources` event (together with `visual_pages` when the active model is multimodal), while only `sources` and `graph_paths` are persisted in `messages.sources_json`; raw payloads are omitted for indexed chat attachments whose IDs appear in the retrieved sources, as well as already-indexed non-image attachments when retrieval is enabled (`retrieval_mode != "off"`) and skipped for a chit-chat/meta turn (keeping images and other unretrieved attachments intact).
- **Deterministic Layer 2 Architectural Guardrails**: Enforced zero-token static checks keep the codebase navigable and prevent boundary drift: `scripts/gen_repo_map.py` generates [docs/repo-map.md](repo-map.md) (verified in CI via `--check`), `backend/.importlinter` enforces `app.api -> app.services -> app.db -> app.schemas -> app.core`, `frontend/eslint.config.js` bans direct `fetch()` calls (bare, `window.fetch`, `globalThis.fetch`, and `self.fetch`) in `App.tsx`, `components/`, and `hooks/` and upward cross-layer imports across `types/`, `lib/`, `hooks/`, and `components/`, and `backend/tests/test_architecture_invariants.py` asserts FastAPI `resolve_client_id` route coverage, zero circular Python imports, valid `--mc-*` CSS tokens, and `_PROMPT_TAG_RE` wrapper sanitization.

---

## 2. Security Model

### Zero-Auth Multi-Visitor Isolation

Visitors can chat immediately with zero registration, while conversations remain isolated per browser:

1. The frontend generates a persistent anonymous client identifier stored in `localStorage` and sends it on every API request via the `X-Client-ID` header (validated against `^[a-zA-Z0-9_-]{8,64}$`).
2. `resolve_client_id()` in `backend/app/core/session.py` mirrors a valid `X-Client-ID` into an `HttpOnly; SameSite=Lax` cookie (`marianne_client_id`). For raw API clients that send neither header nor cookie, the backend generates a UUIDv4 and persists it in the cookie.
3. Every conversation, message, attachment, Knowledge Base document (`/api/knowledge`), indexed RAG chunk (`document_chunks` and `document_chunks_fts`), and extracted knowledge graph row (`graph_entities` and `graph_edges`) — including inline preview and text endpoints (`GET /api/files/{attachment_id}/content` and `/text`) — is strictly scoped by `client_id` (returning `404` on mismatch), preventing two visitors behind the same NAT or office Wi-Fi from accessing each other's history, files, retrieved excerpts, or graph paths. Non-Knowledge-Base conversation chunks and graph entries are additionally restricted to active messages (`Attachment.message_id IS NOT NULL`), ensuring deleted, replaced, or truncated messages cannot leak into subsequent RAG or GraphRAG turns. Attachment responses also set `Vary: X-Client-ID, Cookie` (with `Cache-Control: private, max-age=3600` on `/content`) so browser private caches never serve cached attachment responses after session credentials change.

### Trusted-Proxy IP Rate Limiting

To protect free-tier Google AI Studio quotas without requiring accounts:

- `SlidingWindowRateLimiter` (`backend/app/core/rate_limit.py`) enforces per-minute (`RATE_LIMIT_PER_MINUTE`, default `15`) and per-day (`RATE_LIMIT_PER_DAY`, default `100`) sliding windows in memory with bounded key eviction (`max_tracked_keys=10_000`) to prevent unbounded memory growth.
- When limits are exceeded, the API returns `HTTP 429` with a `Retry-After` header (exposed through CORS `expose_headers`).
- **Spoofing protection**: `extract_client_ip()` ignores `X-Forwarded-For` and `X-Real-IP` by default (`TRUST_PROXY_HEADERS=false`). Behind nginx or a single reverse proxy, set `TRUST_PROXY_HEADERS=true` and `TRUSTED_PROXY_HOPS=1`; on Render (which typically fronts services with Cloudflare plus Render's load balancer), `render.yaml` defaults to `TRUSTED_PROXY_HOPS=2` so the limiter reads the hop appended by the trusted proxy chain (`hops[-TRUSTED_PROXY_HOPS]`) rather than a client-forged leftmost header entry. Operators should verify the actual `X-Forwarded-For` hop count on their live Render service after deployment and adjust `TRUSTED_PROXY_HOPS` if their edge path differs.

### Defense-in-Depth Controls

- **HTTP Security Headers** (set on both Vercel static responses and FastAPI API responses):
  - `X-Content-Type-Options: nosniff`
  - `Referrer-Policy: strict-origin-when-cross-origin`
  - `X-Frame-Options: DENY`
  - `Permissions-Policy: camera=(), microphone=(), geolocation=()`
- **Upload Validation & Safe Serving**: Attachments are size-capped (`MAX_UPLOAD_MB`, default `30 MB`) and validated by file magic bytes (`PNG`, `JPEG`, `WEBP`, `PDF`, UTF-8 text) before storage; Knowledge Base uploads (`POST /api/knowledge/upload`) further restrict inputs to document formats (`PDF`, `TXT`, `MD`) and reject images. Inline previews served via `GET /api/files/{attachment_id}/content` re-check the allowlisted MIME type (`415` otherwise) and set sanitized `Content-Disposition: inline` plus `X-Content-Type-Options: nosniff`, while `GET /api/files/{attachment_id}/text` provides extracted-text fallback if ephemeral disk storage expires.
- **RAG & GraphRAG Prompt-Injection & Query Hardening**: Retrieved document excerpts are wrapped in `<retrieved_context>` tags, document outlines in `<document_outline>` tags, and GraphRAG entity-relation paths in `<knowledge_graph_paths>` tags with explicit untrusted-data system instructions covering all active delimiters; any embedded opening or closing `<retrieved_context>`, `<document_outline>`, or `<knowledge_graph_paths>` tags in source text, filenames, outline headings, entity names, or relations are neutralized (`[closing_tag_removed]`) before prompt injection. User queries are tokenized and quoted (`build_fts5_queries` / `sanitize_fts5_query`) before hitting SQLite FTS5 `MATCH` to prevent FTS5 operator/syntax injection.
- **Non-Root Container Runtime**: `backend/Dockerfile` runs Uvicorn as an unprivileged `appuser` (UID `1000`) and includes a built-in container `HEALTHCHECK` against `/api/health`.

---

## 3. Free-Tier Deployment Checklist (Render + Vercel)

### Step 1: Obtain a Google AI Studio API Key

1. Create a free API key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).
2. Never commit `.env` files to Git; only `.env.example` templates belong in the repository.

### Step 2: Deploy the Backend on Render (Blueprint)

This repository includes a root `render.yaml` Blueprint pre-configured for the Render free Docker tier:

1. In the Render dashboard, select **New -> Blueprint** and connect your GitHub repository.
2. Render automatically reads `render.yaml` (`marianne-chat-api`, `runtime: docker`, `dockerfilePath: ./backend/Dockerfile`, `dockerContext: ./backend`, `plan: free`, `healthCheckPath: /api/health`).
3. Supply the two `sync: false` environment variables when prompted:
   - `GEMINI_API_KEY`: your Google AI Studio API key.
   - `CORS_ORIGINS`: your Vercel production URL (initially you can set a placeholder, then update it right after Step 3, e.g. `https://marianne-chat.vercel.app`).
4. Confirm `TRUST_PROXY_HEADERS=true` and `TRUSTED_PROXY_HOPS=2` remain set (already defined in `render.yaml`). After deploying your live Render service, inspect the incoming `X-Forwarded-For` header hop count during smoke testing and adjust `TRUSTED_PROXY_HOPS` if your edge path differs.
5. Wait for the first build to pass the `/api/health` check and copy your Render service URL (e.g. `https://marianne-chat-api.onrender.com`).

> **Note on Render Free Tier:** Free web services spin down after 15 minutes of inactivity and use an ephemeral filesystem (SQLite data resets on redeploy/restart), which is ideal for a zero-cost portfolio demo.

### Step 3: Deploy the Frontend on Vercel

1. In the Vercel dashboard, click **Add New -> Project** and import the repository.
2. Configure the project:
   - **Root Directory**: `frontend`
   - **Framework Preset**: `Vite`
3. Add the environment variable:
   - `VITE_API_BASE_URL`: your Render backend URL with **no trailing slash** (e.g. `https://marianne-chat-api.onrender.com`).
4. Deploy. `frontend/vercel.json` automatically configures SPA fallback rewrites (`/(.*)` -> `/index.html`) and security response headers.

### Step 4: Wire CORS & Verify Production

1. Copy your live Vercel URL (e.g. `https://marianne-chat.vercel.app`) into the Render service's `CORS_ORIGINS` environment variable (comma-separated if you also attach a custom domain) and let Render redeploy.
2. Verify the backend health endpoint and security headers:
   ```bash
   curl -i https://marianne-chat-api.onrender.com/api/health
   ```
   Confirm `200 OK`, `"status": "ok"`, `"api_key_configured": true`, and the four security headers (`X-Content-Type-Options`, `Referrer-Policy`, `X-Frame-Options`, `Permissions-Policy`).
3. Open your Vercel URL in a private browser window and send a test prompt to confirm SSE streaming works end-to-end.
