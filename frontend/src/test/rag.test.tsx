import { act, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { useKnowledgeBase } from "../hooks/useKnowledgeBase";
import { resetClientIdCache } from "../lib/clientId";
import { buildConversationMarkdown } from "../lib/exportConversation";
import {
  formatEmbeddingStatus,
  knowledgeDocumentToAttachment,
  RAG_STORAGE_KEY,
  RETRIEVAL_MODE_STORAGE_KEY,
} from "../lib/knowledge";
import type { KnowledgeDocument, ModelsCatalog, Persona, RetrievedSource } from "../types/chat";

function createSseStream(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
}

const SAMPLE_MODELS: ModelsCatalog = {
  default_model: "auto",
  fallback_chain: ["gemini-3.5-flash-lite"],
  flagship_models: [],
  models: [
    {
      id: "gemini-3.5-flash-lite",
      label: "Gemini 3.5 Flash-Lite",
      short_label: "Flash-Lite 3.5",
      tier: "balanced",
      description: "Primary model",
      quota_label: "500 RPD",
      supports_multimodal: true,
      supports_system_instruction: true,
    },
  ],
};

const SAMPLE_PERSONAS: Persona[] = [
  {
    id: "general",
    name: "Assistant Général",
    short_name: "Général",
    description: "Réponses claires et concises",
    system_prompt: "Default general prompt",
  },
];

const DEMO_DOC: KnowledgeDocument = {
  id: "kb-demo-1",
  filename: "Guide_Marianne_Chat_Demo.md",
  mime_type: "text/markdown",
  size_bytes: 3420,
  chunk_count: 5,
  embedding_status: "indexed",
  created_at: "2026-06-15T10:00:00.000Z",
};

const UPLOADED_DOC: KnowledgeDocument = {
  id: "kb-user-1",
  filename: "Circulaire_Budget.pdf",
  mime_type: "application/pdf",
  size_bytes: 12800,
  chunk_count: 3,
  embedding_status: "bm25_only",
  created_at: "2026-06-15T10:05:00.000Z",
};

const SAMPLE_SOURCES: RetrievedSource[] = [
  {
    index: 1,
    chunk_id: "chunk-1",
    attachment_id: "kb-demo-1",
    filename: "Guide_Marianne_Chat_Demo.md",
    page_number: 2,
    excerpt: "Marianne Chat enchaîne automatiquement plusieurs modèles en cas de HTTP 429.",
    score: 0.0325,
    retrieval_mode: "hybrid",
  },
  {
    index: 2,
    chunk_id: "chunk-2",
    attachment_id: "kb-demo-1",
    filename: "Guide_Marianne_Chat_Demo.md",
    page_number: 3,
    excerpt: "La recherche hybride combine SQLite FTS5 BM25 et gemini-embedding-001 via RRF.",
    score: 0.0291,
    retrieval_mode: "hybrid",
  },
];

function stubBlobUrls(blobUrl = "blob:rag-doc") {
  Object.defineProperty(URL, "createObjectURL", {
    value: vi.fn(() => blobUrl),
    configurable: true,
  });
  Object.defineProperty(URL, "revokeObjectURL", {
    value: vi.fn(),
    configurable: true,
  });
}

function handleBaseRoutes(url: string): Response | null {
  if (url.endsWith("/api/models")) {
    return new Response(JSON.stringify(SAMPLE_MODELS), { status: 200 });
  }
  if (url.endsWith("/api/personas")) {
    return new Response(JSON.stringify(SAMPLE_PERSONAS), { status: 200 });
  }
  return null;
}

describe("Hybrid RAG Knowledge Base, toggle, and clickable source citations", () => {
  beforeEach(() => {
    window.localStorage.clear();
    resetClientIdCache();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("loads the 1-click Demo Document, uploads a document, previews it, and deletes documents in Sidebar", async () => {
    const user = userEvent.setup();
    let docs: KnowledgeDocument[] = [];
    const deletedIds: string[] = [];
    stubBlobUrls("blob:kb-doc");

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const base = handleBaseRoutes(url);
      if (base) return base;
      if (url.endsWith("/api/conversations")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/knowledge") && (!init?.method || init.method === "GET")) {
        return new Response(JSON.stringify(docs), { status: 200 });
      }
      if (url.endsWith("/api/knowledge/demo") && init?.method === "POST") {
        docs = [DEMO_DOC, ...docs.filter((d) => d.id !== DEMO_DOC.id)];
        return new Response(JSON.stringify(DEMO_DOC), { status: 201 });
      }
      if (url.endsWith("/api/knowledge/upload") && init?.method === "POST") {
        docs = [UPLOADED_DOC, ...docs];
        return new Response(JSON.stringify(UPLOADED_DOC), { status: 201 });
      }
      if (url.includes("/api/knowledge/") && init?.method === "DELETE") {
        const id = url.split("/api/knowledge/")[1];
        deletedIds.push(id);
        docs = docs.filter((d) => d.id !== id);
        return new Response(null, { status: 204 });
      }
      if (url.endsWith("/api/files/kb-demo-1/content")) {
        return new Response("# Guide de référence Marianne Chat", {
          status: 200,
          headers: { "Content-Type": "text/markdown" },
        });
      }
      return new Response("Not Found", { status: 404 });
    });

    render(<App />);

    await user.click(await screen.findByRole("button", { name: /Charger un document de démo/i }));

    expect(await screen.findByText("Guide_Marianne_Chat_Demo.md")).toBeInTheDocument();
    expect(screen.getByText("5 blocs · Hybride")).toBeInTheDocument();
    expect(screen.getByTestId("kb-doc-count")).toHaveTextContent("1");

    await user.click(screen.getByText("Guide_Marianne_Chat_Demo.md"));
    expect(await screen.findByRole("dialog", { name: "Guide_Marianne_Chat_Demo.md" })).toBeInTheDocument();
    expect(await screen.findByText("Guide de référence Marianne Chat")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Fermer l'aperçu" }));

    fireEvent.change(screen.getByLabelText("Téléverser un document dans la base documentaire"), {
      target: {
        files: [new File(["%PDF-1.4"], "Circulaire_Budget.pdf", { type: "application/pdf" })],
      },
    });

    expect(await screen.findByText("Circulaire_Budget.pdf")).toBeInTheDocument();
    expect(screen.getByText("3 blocs · BM25")).toBeInTheDocument();
    expect(screen.getByTestId("kb-doc-count")).toHaveTextContent("2");

    await user.click(screen.getByRole("button", { name: "Supprimer Circulaire_Budget.pdf" }));
    await waitFor(() => {
      expect(screen.queryByText("Circulaire_Budget.pdf")).not.toBeInTheDocument();
    });
    expect(deletedIds).toEqual(["kb-user-1"]);
    expect(screen.getByTestId("kb-doc-count")).toHaveTextContent("1");
  });

  it("toggles use_rag, persists in localStorage, streams SSE sources, expands excerpt, and opens full document modal", async () => {
    const user = userEvent.setup();
    const sentPayloads: Array<Record<string, unknown>> = [];
    const regenPayloads: Array<Record<string, unknown>> = [];
    const nowIso = "2026-06-15T10:10:00.000Z";
    stubBlobUrls("blob:source-doc");

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const base = handleBaseRoutes(url);
      if (base) return base;
      if (url.endsWith("/api/knowledge")) {
        return new Response(JSON.stringify([DEMO_DOC]), { status: 200 });
      }
      if (url.endsWith("/api/conversations") && (!init?.method || init.method === "GET")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/conversations") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            id: "conv-rag",
            title: "Nouvelle conversation",
            persona_id: "general",
            system_prompt: null,
            model_id: "auto",
            created_at: nowIso,
            updated_at: nowIso,
          }),
          { status: 201 }
        );
      }
      if (url.endsWith("/api/conversations/conv-rag/messages/stream")) {
        const body = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
        sentPayloads.push(body);
        const frames = [
          'event: meta\ndata: {"conversation_id":"conv-rag","user_message_id":"u-1","assistant_message_id":"a-1","model_used":"gemini-3.5-flash-lite","requested_model":"auto","fallback_from":null}\n\n',
          ...(body.use_rag !== false
            ? [`event: sources\ndata: ${JSON.stringify({ sources: SAMPLE_SOURCES })}\n\n`]
            : []),
          'event: token\ndata: {"text":"Le repli multi-modèles gère les erreurs 429 [1] et RRF [2]."}\n\n',
          'event: done\ndata: {"conversation_id":"conv-rag","message_id":"a-1","model_used":"gemini-3.5-flash-lite","fallback_from":null,"finish_reason":"stop"}\n\n',
        ];
        return new Response(createSseStream(frames), {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      }
      if (url.endsWith("/api/conversations/conv-rag/messages/a-1/regenerate")) {
        regenPayloads.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
        return new Response(
          createSseStream([
            'event: meta\ndata: {"conversation_id":"conv-rag","user_message_id":"u-1","assistant_message_id":"a-2","model_used":"gemini-3.5-flash-lite","requested_model":"auto","fallback_from":null}\n\n',
            'event: token\ndata: {"text":"Réponse régénérée sans RAG."}\n\n',
            'event: done\ndata: {"conversation_id":"conv-rag","message_id":"a-2","model_used":"gemini-3.5-flash-lite","fallback_from":null,"finish_reason":"stop"}\n\n',
          ]),
          { status: 200, headers: { "Content-Type": "text/event-stream" } }
        );
      }
      if (url.endsWith("/api/files/kb-demo-1/content")) {
        return new Response("# Contenu complet du guide démo", {
          status: 200,
          headers: { "Content-Type": "text/markdown" },
        });
      }
      return new Response("Not Found", { status: 404 });
    });

    render(<App />);

    const modeGroup = await screen.findByRole("radiogroup", {
      name: /Mode de recherche documentaire/i,
    });
    const ragGraphRadio = screen.getByRole("radio", { name: "RAG + Graph" });
    const offRadio = screen.getByRole("radio", { name: "Sans RAG" });
    expect(ragGraphRadio).toHaveAttribute("aria-checked", "true");
    await waitFor(() => expect(modeGroup).toHaveTextContent("(1)"));

    await user.type(screen.getByLabelText("Message à envoyer"), "Comment fonctionne le RAG ?{Enter}");
    expect(await screen.findByText(/Le repli multi-modèles gère les erreurs 429/)).toBeInTheDocument();
    expect(sentPayloads[0]?.use_rag).toBe(true);
    expect(sentPayloads[0]?.retrieval_mode).toBe("graphrag");

    const citationOne = await screen.findByRole("button", {
      name: /\[1\].*Guide_Marianne_Chat_Demo\.md.*p\. 2/i,
    });
    expect(citationOne).toHaveAttribute("aria-expanded", "false");

    await user.click(citationOne);
    expect(citationOne).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText(/Marianne Chat enchaîne automatiquement plusieurs modèles/)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Ouvrir le document/i }));
    expect(await screen.findByRole("dialog", { name: "Guide_Marianne_Chat_Demo.md" })).toBeInTheDocument();
    expect(await screen.findByText("Contenu complet du guide démo")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Fermer l'aperçu" }));

    await user.click(offRadio);
    expect(offRadio).toHaveAttribute("aria-checked", "true");
    expect(window.localStorage.getItem(RAG_STORAGE_KEY)).toBe("false");
    expect(window.localStorage.getItem(RETRIEVAL_MODE_STORAGE_KEY)).toBe("off");

    await user.click(screen.getByRole("button", { name: "Régénérer la réponse" }));
    expect(await screen.findByText("Réponse régénérée sans RAG.")).toBeInTheDocument();
    expect(regenPayloads[0]?.use_rag).toBe(false);
    expect(regenPayloads[0]?.retrieval_mode).toBe("off");
  });

  it("selects GraphRAG mode, renders Pont graphe badge and collapsible graph paths drawer", async () => {
    const user = userEvent.setup();
    const sentPayloads: Array<Record<string, unknown>> = [];
    const nowIso = "2026-06-15T10:20:00.000Z";

    const graphSources: RetrievedSource[] = [
      ...SAMPLE_SOURCES,
      {
        index: 3,
        chunk_id: "chunk-bridge-10",
        attachment_id: "kb-demo-1",
        filename: "Guide_Marianne_Chat_Demo.md",
        page_number: 10,
        excerpt: "Le coordinateur relie FTS5 et le graphe de connaissances.",
        score: 2.0,
        retrieval_mode: "graph_bridge",
      },
    ];
    const sampleGraphPaths = [
      {
        source_entity: "SQLite FTS5",
        relation: "uses",
        target_entity: "Reciprocal Rank Fusion",
        hop: 1,
        weight: 2.0,
        attachment_id: "kb-demo-1",
        filename: "Guide_Marianne_Chat_Demo.md",
        evidence_chunk_id: "chunk-bridge-10",
        evidence_page: 10,
        evidence_excerpt: "SQLite FTS5 uses Reciprocal Rank Fusion across chapters.",
      },
    ];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const base = handleBaseRoutes(url);
      if (base) return base;
      if (url.endsWith("/api/knowledge")) {
        return new Response(JSON.stringify([DEMO_DOC]), { status: 200 });
      }
      if (url.endsWith("/api/conversations") && (!init?.method || init.method === "GET")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/conversations") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            id: "conv-graphrag",
            title: "Nouvelle conversation",
            persona_id: "general",
            system_prompt: null,
            model_id: "auto",
            created_at: nowIso,
            updated_at: nowIso,
          }),
          { status: 201 }
        );
      }
      if (url.endsWith("/api/conversations/conv-graphrag/messages/stream")) {
        sentPayloads.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
        return new Response(
          createSseStream([
            'event: meta\ndata: {"conversation_id":"conv-graphrag","user_message_id":"u-g1","assistant_message_id":"a-g1","model_used":"gemini-3.5-flash-lite","requested_model":"auto","fallback_from":null}\n\n',
            `event: sources\ndata: ${JSON.stringify({ sources: graphSources, graph_paths: sampleGraphPaths })}\n\n`,
            'event: token\ndata: {"text":"SQLite FTS5 est relié à RRF [3]."}\n\n',
            'event: done\ndata: {"conversation_id":"conv-graphrag","message_id":"a-g1","model_used":"gemini-3.5-flash-lite","fallback_from":null,"finish_reason":"stop"}\n\n',
          ]),
          { status: 200, headers: { "Content-Type": "text/event-stream" } }
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    render(<App />);
    const graphRadio = await screen.findByRole("radio", { name: "RAG + Graph" });
    expect(graphRadio).toHaveAttribute("aria-checked", "true");

    await user.type(screen.getByLabelText("Message à envoyer"), "Relier FTS5 et RRF{Enter}");
    expect(await screen.findByText(/SQLite FTS5 est relié à RRF/)).toBeInTheDocument();
    expect(sentPayloads[0]?.retrieval_mode).toBe("graphrag");
    expect(sentPayloads[0]?.use_rag).toBe(true);

    expect(screen.getByText("RAG + Graph", { selector: "span" })).toBeInTheDocument();
    expect(screen.getByText("Pont graphe")).toBeInTheDocument();

    const drawerToggle = screen.getByRole("button", { name: /Relations du graphe \(1\)/i });
    expect(drawerToggle).toHaveAttribute("aria-expanded", "false");
    await user.click(drawerToggle);
    expect(drawerToggle).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText("SQLite FTS5")).toBeInTheDocument();
    expect(screen.getByText("Reciprocal Rank Fusion")).toBeInTheDocument();
  });

  it("renders persisted sources when loading an existing conversation and includes them in Markdown export", async () => {
    const user = userEvent.setup();
    const nowIso = "2026-06-15T11:00:00.000Z";
    const savedConv = {
      id: "conv-saved-rag",
      title: "Architecture RAG",
      persona_id: "general",
      system_prompt: null,
      model_id: "auto",
      created_at: nowIso,
      updated_at: nowIso,
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      const base = handleBaseRoutes(url);
      if (base) return base;
      if (url.endsWith("/api/knowledge")) {
        return new Response(JSON.stringify([DEMO_DOC]), { status: 200 });
      }
      if (url.endsWith("/api/conversations")) {
        return new Response(JSON.stringify([savedConv]), { status: 200 });
      }
      if (url.endsWith("/api/conversations/conv-saved-rag")) {
        return new Response(
          JSON.stringify({
            ...savedConv,
            messages: [
              {
                id: "u-persisted",
                conversation_id: savedConv.id,
                role: "user",
                content: "Explique la fusion RRF.",
                created_at: nowIso,
                attachments: [],
              },
              {
                id: "a-persisted",
                conversation_id: savedConv.id,
                role: "assistant",
                content: "La fusion RRF combine BM25 et embeddings denses [2].",
                model_used: "gemini-3.5-flash-lite",
                created_at: nowIso,
                attachments: [],
                sources: [SAMPLE_SOURCES[1]],
              },
            ],
          }),
          { status: 200 }
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    render(<App />);

    await user.click(await screen.findByRole("button", { name: "Architecture RAG" }));
    expect(await screen.findByText(/La fusion RRF combine BM25 et embeddings denses/)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /\[2\].*Guide_Marianne_Chat_Demo\.md.*p\. 3/i }));
    expect(screen.getByText(/La recherche hybride combine SQLite FTS5 BM25/)).toBeInTheDocument();

    const exported = buildConversationMarkdown({
      title: "Architecture RAG",
      messages: [
        {
          id: "a-persisted",
          conversation_id: savedConv.id,
          role: "assistant",
          content: "La fusion RRF combine BM25 et embeddings denses [2].",
          model_used: "gemini-3.5-flash-lite",
          created_at: nowIso,
          attachments: [],
          sources: [SAMPLE_SOURCES[1]],
        },
      ],
    });
    expect(exported).toContain("**Sources :**");
    expect(exported).toContain(
      "- [2] `Guide_Marianne_Chat_Demo.md` · p. 3 (Hybride) — La recherche hybride combine SQLite FTS5 BM25"
    );
  });

  it("clears loading when a demo load supersedes an in-flight initial knowledge fetch and returns to empty state after deletion", async () => {
    const user = userEvent.setup();
    let resolveInitialFetch!: (res: Response) => void;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const base = handleBaseRoutes(url);
      if (base) return base;
      if (url.endsWith("/api/conversations")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/knowledge") && (!init?.method || init.method === "GET")) {
        return await new Promise<Response>((resolve) => {
          resolveInitialFetch = resolve;
        });
      }
      if (url.endsWith("/api/knowledge/demo") && init?.method === "POST") {
        return new Response(JSON.stringify(DEMO_DOC), { status: 201 });
      }
      if (url.endsWith(`/api/knowledge/${DEMO_DOC.id}`) && init?.method === "DELETE") {
        return new Response(null, { status: 204 });
      }
      return new Response("Not Found", { status: 404 });
    });

    render(<App />);

    expect(await screen.findByText("Chargement…")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Document démo" }));
    expect(await screen.findByText("Guide_Marianne_Chat_Demo.md")).toBeInTheDocument();

    resolveInitialFetch(new Response(JSON.stringify([]), { status: 200 }));

    await user.click(screen.getByRole("button", { name: "Supprimer Guide_Marianne_Chat_Demo.md" }));
    expect(await screen.findByRole("button", { name: /Charger un document de démo/i })).toBeInTheDocument();
    expect(screen.queryByText("Chargement…")).not.toBeInTheDocument();
  });

  it("distinguishes unindexed documents from BM25 and Hybrid documents in badges and attachment conversion", async () => {
    const unindexedDoc: KnowledgeDocument = {
      id: "kb-scan-1",
      filename: "Scan_Sans_Texte.pdf",
      mime_type: "application/pdf",
      size_bytes: 20480,
      chunk_count: 0,
      embedding_status: "none",
      created_at: "2026-06-15T10:15:00.000Z",
    };

    expect(formatEmbeddingStatus("indexed")).toBe("Hybride");
    expect(formatEmbeddingStatus("partial")).toBe("Hybride (partiel)");
    expect(formatEmbeddingStatus("bm25_only")).toBe("BM25");
    expect(formatEmbeddingStatus("none")).toBe("Non indexé");
    expect(knowledgeDocumentToAttachment(unindexedDoc).has_extracted_text).toBe(false);
    expect(knowledgeDocumentToAttachment(UPLOADED_DOC).has_extracted_text).toBe(true);
    expect(knowledgeDocumentToAttachment(DEMO_DOC).has_extracted_text).toBe(true);

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      const base = handleBaseRoutes(url);
      if (base) return base;
      if (url.endsWith("/api/conversations")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/knowledge")) {
        return new Response(JSON.stringify([unindexedDoc, UPLOADED_DOC, DEMO_DOC]), {
          status: 200,
        });
      }
      return new Response("Not Found", { status: 404 });
    });

    render(<App />);

    expect(await screen.findByText("Scan_Sans_Texte.pdf")).toBeInTheDocument();
    expect(screen.getByText("0 blocs · Non indexé")).toBeInTheDocument();
    expect(screen.getByText("3 blocs · BM25")).toBeInTheDocument();
    expect(screen.getByText("5 blocs · Hybride")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /Tester le RAG avec le guide démo/i })
    ).not.toBeInTheDocument();
  });

  it("prevents duplicate concurrent delete and upload requests for knowledge base documents", async () => {
    const user = userEvent.setup();
    let deleteCalls = 0;
    let uploadCalls = 0;
    let resolveDelete!: (res: Response) => void;
    let resolveUpload!: (res: Response) => void;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const base = handleBaseRoutes(url);
      if (base) return base;
      if (url.endsWith("/api/conversations")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/knowledge") && (!init?.method || init.method === "GET")) {
        return new Response(JSON.stringify([UPLOADED_DOC]), { status: 200 });
      }
      if (url.endsWith(`/api/knowledge/${UPLOADED_DOC.id}`) && init?.method === "DELETE") {
        deleteCalls += 1;
        if (deleteCalls > 1) {
          return new Response(JSON.stringify({ detail: "Knowledge Base document not found." }), {
            status: 404,
          });
        }
        return await new Promise<Response>((resolve) => {
          resolveDelete = resolve;
        });
      }
      if (url.endsWith("/api/knowledge/upload") && init?.method === "POST") {
        uploadCalls += 1;
        return await new Promise<Response>((resolve) => {
          resolveUpload = resolve;
        });
      }
      return new Response("Not Found", { status: 404 });
    });

    render(<App />);

    const deleteButton = await screen.findByRole("button", {
      name: "Supprimer Circulaire_Budget.pdf",
    });
    await user.click(deleteButton);
    expect(deleteButton).toBeDisabled();
    fireEvent.click(deleteButton);
    expect(deleteCalls).toBe(1);

    resolveDelete(new Response(null, { status: 204 }));
    await waitFor(() => {
      expect(screen.queryByText("Circulaire_Budget.pdf")).not.toBeInTheDocument();
    });
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();

    const { result } = renderHook(() => useKnowledgeBase({ isBackendReady: false }));
    const sampleFile = new File(["hello"], "note.txt", { type: "text/plain" });
    let firstUpload!: Promise<KnowledgeDocument | null>;
    let secondUpload!: Promise<KnowledgeDocument | null>;
    await act(async () => {
      firstUpload = result.current.uploadDocument(sampleFile);
      secondUpload = result.current.uploadDocument(sampleFile);
    });
    expect(uploadCalls).toBe(1);
    expect(await secondUpload).toBeNull();

    await act(async () => {
      resolveUpload(new Response(JSON.stringify(UPLOADED_DOC), { status: 201 }));
      expect(await firstUpload).toEqual(UPLOADED_DOC);
    });
  });

  it("migrates legacy 'rag' localStorage retrieval mode to 'graphrag' and defaults to 'RAG + Graph'", () => {
    window.localStorage.setItem(RETRIEVAL_MODE_STORAGE_KEY, "rag");

    const { result } = renderHook(() => useKnowledgeBase({ isBackendReady: false }));
    expect(result.current.retrievalMode).toBe("graphrag");
    expect(result.current.useRag).toBe(true);
    expect(window.localStorage.getItem(RETRIEVAL_MODE_STORAGE_KEY)).toBe("graphrag");
  });

  it("parses visual_pages from SSE sources and renders the monochrome Vision PDF badge", async () => {
    const user = userEvent.setup();
    const nowIso = "2026-06-15T10:30:00.000Z";
    const visualPages = [
      {
        attachment_id: "kb-pdf-1",
        filename: "Rapport_Financier.pdf",
        page_number: 62,
        reason: "Tableau synthétique",
      },
      {
        attachment_id: "kb-pdf-1",
        filename: "Rapport_Financier.pdf",
        page_number: 483,
      },
    ];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const base = handleBaseRoutes(url);
      if (base) return base;
      if (url.endsWith("/api/knowledge")) {
        return new Response(JSON.stringify([DEMO_DOC]), { status: 200 });
      }
      if (url.endsWith("/api/conversations") && (!init?.method || init.method === "GET")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/conversations") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            id: "conv-vision",
            title: "Nouvelle conversation",
            persona_id: "general",
            system_prompt: null,
            model_id: "auto",
            created_at: nowIso,
            updated_at: nowIso,
          }),
          { status: 201 }
        );
      }
      if (url.endsWith("/api/conversations/conv-vision/messages/stream")) {
        return new Response(
          createSseStream([
            'event: meta\ndata: {"conversation_id":"conv-vision","user_message_id":"u-v1","assistant_message_id":"a-v1","model_used":"gemini-3.5-flash-lite","requested_model":"auto","fallback_from":null}\n\n',
            `event: sources\ndata: ${JSON.stringify({ sources: SAMPLE_SOURCES, visual_pages: visualPages })}\n\n`,
            'event: token\ndata: {"text":"Voici les chiffres des pages 62 et 483 [1]."}\n\n',
            'event: done\ndata: {"conversation_id":"conv-vision","message_id":"a-v1","model_used":"gemini-3.5-flash-lite","fallback_from":null,"finish_reason":"stop"}\n\n',
          ]),
          { status: 200, headers: { "Content-Type": "text/event-stream" } }
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    render(<App />);

    await user.type(screen.getByLabelText("Message à envoyer"), "Analyse les tableaux{Enter}");
    expect(await screen.findByText(/Voici les chiffres des pages 62 et 483/)).toBeInTheDocument();

    const visionBadge = screen.getByText("Vision PDF · p. 62, 483");
    expect(visionBadge).toBeInTheDocument();
    const badgeContainer = visionBadge.closest("[title]");
    expect(badgeContainer).toHaveAttribute(
      "title",
      expect.stringContaining("Rapport_Financier.pdf (p. 62 — Tableau synthétique), Rapport_Financier.pdf (p. 483)")
    );
  });
});
