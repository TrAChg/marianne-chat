import { act, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { AttachmentPreviewModal } from "../components/AttachmentPreviewModal";
import { Composer } from "../components/Composer";
import { MarkdownRenderer } from "../components/MarkdownRenderer";
import { MessageItem } from "../components/MessageItem";
import { Sidebar } from "../components/Sidebar";
import { TopBar } from "../components/TopBar";
import { useChatSession } from "../hooks/useChatSession";
import { resetClientIdCache } from "../lib/clientId";
import {
  buildConversationMarkdown,
  downloadConversationMarkdown,
  slugifyTitle,
} from "../lib/exportConversation";
import { THEME_STORAGE_KEY } from "../lib/theme";
import type { AttachmentItem, ModelsCatalog, Persona } from "../types/chat";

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
  fallback_chain: [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
  ],
  flagship_models: ["gemini-3.8-flash", "gemini-4-hydrogen"],
  models: [
    {
      id: "gemini-3.5-flash-lite",
      label: "Gemini 3.5 Flash-Lite",
      short_label: "Flash-Lite 3.5",
      tier: "balanced",
      description: "Primary high-quota model",
      quota_label: "500 RPD",
      supports_multimodal: true,
      supports_system_instruction: true,
    },
    {
      id: "gemini-3.8-flash",
      label: "Gemini 3.8 Flash",
      short_label: "Flash 3.8",
      tier: "flagship",
      description: "Flagship speed model",
      quota_label: "20 RPD",
      supports_multimodal: true,
      supports_system_instruction: true,
    },
    {
      id: "gemma-4-31b-it",
      label: "Gemma 4 31B",
      short_label: "Gemma 31B",
      tier: "open",
      description: "Open fallback",
      quota_label: "14.4K RPD",
      supports_multimodal: false,
      supports_system_instruction: false,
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
  {
    id: "engineer",
    name: "Ingénieur IA & Code",
    short_name: "Ingénieur",
    description: "Assistance technique rigoureuse",
    system_prompt: "Default engineer prompt",
  },
];

describe("Composer and attachment chips", () => {
  it("sends on Enter, inserts newline on Shift+Enter, and handles stop button", async () => {
    const user = userEvent.setup();
    const onSend = vi.fn();
    const onStop = vi.fn();

    const { rerender } = render(
      <Composer
        attachments={[]}
        isUploading={false}
        isStreaming={false}
        onSend={onSend}
        onStop={onStop}
        onUploadFiles={vi.fn()}
        onRemoveAttachment={vi.fn()}
      />
    );

    const textarea = screen.getByLabelText("Message à envoyer");
    await user.type(textarea, "Ligne 1{Shift>}{Enter}{/Shift}Ligne 2");
    expect(onSend).not.toHaveBeenCalled();
    expect(textarea).toHaveValue("Ligne 1\nLigne 2");

    await user.keyboard("{Enter}");
    expect(onSend).toHaveBeenCalledWith("Ligne 1\nLigne 2");
    expect(textarea).toHaveValue("");

    rerender(
      <Composer
        attachments={[]}
        isUploading={false}
        isStreaming={true}
        onSend={onSend}
        onStop={onStop}
        onUploadFiles={vi.fn()}
        onRemoveAttachment={vi.fn()}
      />
    );

    await user.click(screen.getByRole("button", { name: "Arrêter la génération" }));
    expect(onStop).toHaveBeenCalledTimes(1);
  });

  it("renders attachment chips and removes them on click", async () => {
    const user = userEvent.setup();
    const onRemove = vi.fn();
    const attachments: AttachmentItem[] = [
      {
        id: "att-1",
        filename: "rapport-2026.pdf",
        mime_type: "application/pdf",
        size_bytes: 2048,
        is_image: false,
        has_extracted_text: true,
        created_at: new Date().toISOString(),
      },
      {
        id: "att-2",
        filename: "diagramme.png",
        mime_type: "image/png",
        size_bytes: 5120,
        is_image: true,
        has_extracted_text: false,
        created_at: new Date().toISOString(),
      },
    ];

    render(
      <Composer
        attachments={attachments}
        isUploading={false}
        isStreaming={false}
        onSend={vi.fn()}
        onStop={vi.fn()}
        onUploadFiles={vi.fn()}
        onRemoveAttachment={onRemove}
      />
    );

    expect(screen.getByText("rapport-2026.pdf")).toBeInTheDocument();
    expect(screen.getByText("diagramme.png")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Retirer rapport-2026.pdf" }));
    expect(onRemove).toHaveBeenCalledWith("att-1");
  });
});

describe("TopBar persona switching and custom system prompt", () => {
  it("switches persona, opens system prompt drawer, and displays fallback status", async () => {
    const user = userEvent.setup();
    const onSelectPersona = vi.fn();
    const onSaveSystemPrompt = vi.fn();

    render(
      <TopBar
        isSidebarOpen={true}
        onOpenSidebar={vi.fn()}
        modelsCatalog={SAMPLE_MODELS}
        personas={SAMPLE_PERSONAS}
        selectedModelId="auto"
        selectedPersonaId="general"
        customSystemPrompt=""
        fallbackNotice={{ modelUsed: "gemma-4-31b-it", fallbackFrom: "gemini-3.8-flash" }}
        onSelectModel={vi.fn()}
        onSelectPersona={onSelectPersona}
        onSaveSystemPrompt={onSaveSystemPrompt}
      />
    );

    expect(screen.getByRole("status")).toHaveTextContent("Repli · gemma-4-31b-it");

    const personaSelect = screen.getByLabelText("Sélection du persona");
    await user.selectOptions(personaSelect, "engineer");
    expect(onSelectPersona).toHaveBeenCalledWith("engineer");

    await user.click(screen.getByRole("button", { name: /Prompt système/i }));
    const promptInput = screen.getByLabelText("Prompt système personnalisé");
    await user.type(promptInput, "Réponds uniquement en trois points.");
    await user.click(screen.getByRole("button", { name: "Appliquer" }));

    expect(onSaveSystemPrompt).toHaveBeenCalledWith("Réponds uniquement en trois points.");
  });
});

describe("useChatSession streaming hook", () => {
  beforeEach(() => {
    window.localStorage.clear();
    resetClientIdCache();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("streams SSE tokens, updates fallback notice and title, and sends X-Client-ID", async () => {
    const capturedHeaders: Record<string, string>[] = [];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const headersObj: Record<string, string> = {};
      if (init?.headers instanceof Headers) {
        init.headers.forEach((val, key) => {
          headersObj[key.toLowerCase()] = val;
        });
      }
      capturedHeaders.push(headersObj);

      if (url.endsWith("/api/models")) {
        return new Response(JSON.stringify(SAMPLE_MODELS), { status: 200 });
      }
      if (url.endsWith("/api/personas")) {
        return new Response(JSON.stringify(SAMPLE_PERSONAS), { status: 200 });
      }
      if (url.includes("/api/conversations") && (!init?.method || init.method === "GET")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/conversations") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            id: "conv-1",
            title: "Nouvelle conversation",
            persona_id: "general",
            system_prompt: null,
            model_id: "auto",
            created_at: new Date().toISOString(),
            updated_at: new Date().toISOString(),
          }),
          { status: 201 }
        );
      }
      if (url.endsWith("/api/conversations/conv-1/messages/stream")) {
        const sseChunks = [
          'event: meta\ndata: {"conversation_id":"conv-1","user_message_id":"u1","assistant_message_id":"a1","model_used":"gemma-4-31b-it","requested_model":"auto","fallback_from":"gemini-3.5-flash-lite"}\n\n',
          'event: token\ndata: {"text":"Bonjour "}\n\n',
          'event: token\ndata: {"text":"Marianne."}\n\n',
          'event: title\ndata: {"conversation_id":"conv-1","title":"Accueil Marianne"}\n\n',
          'event: done\ndata: {"conversation_id":"conv-1","message_id":"a1","model_used":"gemma-4-31b-it","fallback_from":"gemini-3.5-flash-lite","finish_reason":"stop"}\n\n',
        ];
        return new Response(createSseStream(sseChunks), {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      }
      return new Response("Not Found", { status: 404 });
    });

    const { result } = renderHook(() => useChatSession());

    await waitFor(() => {
      expect(result.current.personas).toHaveLength(2);
    });

    await act(async () => {
      await result.current.sendMessage("Bonjour !");
    });

    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[0].content).toBe("Bonjour !");
    expect(result.current.messages[1].content).toBe("Bonjour Marianne.");
    expect(result.current.messages[1].model_used).toBe("gemma-4-31b-it");
    expect(typeof result.current.messages[1].ttft_ms).toBe("number");
    expect(result.current.messages[1].ttft_ms).toBeGreaterThanOrEqual(0);
    expect(result.current.fallbackNotice).toEqual({
      modelUsed: "gemma-4-31b-it",
      fallbackFrom: "gemini-3.5-flash-lite",
    });
    expect(capturedHeaders.every((h) => Boolean(h["x-client-id"]))).toBe(true);
  });

  it("rolls back optimistic edits, attachments, and regenerations on HTTP 429 and clears streaming on premature EOF", async () => {
    let streamMode: "normal" | "429" | "premature-eof" = "normal";
    let regenMode: "429" | "normal" = "429";

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/models")) {
        return new Response(JSON.stringify(SAMPLE_MODELS), { status: 200 });
      }
      if (url.endsWith("/api/personas")) {
        return new Response(JSON.stringify(SAMPLE_PERSONAS), { status: 200 });
      }
      if (url.includes("/api/conversations") && (!init?.method || init.method === "GET")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/files/upload") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            id: "att-keep",
            filename: "note.txt",
            mime_type: "text/plain",
            size_bytes: 12,
            is_image: false,
            has_extracted_text: true,
            created_at: new Date().toISOString(),
          }),
          { status: 201 }
        );
      }
      if (url.endsWith("/api/conversations") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            id: "conv-rb",
            title: "Nouvelle conversation",
            persona_id: "general",
            system_prompt: null,
            model_id: "auto",
            created_at: new Date().toISOString(),
            updated_at: new Date().toISOString(),
          }),
          { status: 201 }
        );
      }
      if (url.endsWith("/api/conversations/conv-rb/messages/stream")) {
        if (streamMode === "429") {
          return new Response(
            JSON.stringify({
              detail: {
                error: "rate_limit_exceeded",
                message: "Rate limit exceeded",
                retry_after: 42,
              },
            }),
            { status: 429, headers: { "Retry-After": "42" } }
          );
        }
        if (streamMode === "premature-eof") {
          return new Response(
            createSseStream([
              'event: meta\ndata: {"conversation_id":"conv-rb","user_message_id":"u2","assistant_message_id":"a2","model_used":"gemini-3.5-flash-lite","requested_model":"auto","fallback_from":null}\n\n',
              'event: token\ndata: {"text":"Partiel"}\n\n',
            ]),
            { status: 200, headers: { "Content-Type": "text/event-stream" } }
          );
        }
        return new Response(
          createSseStream([
            'event: meta\ndata: {"conversation_id":"conv-rb","user_message_id":"u1","assistant_message_id":"a1","model_used":"gemini-3.5-flash-lite","requested_model":"auto","fallback_from":null}\n\n',
            'event: token\ndata: {"text":"Réponse initiale"}\n\n',
            'event: done\ndata: {"conversation_id":"conv-rb","message_id":"a1","model_used":"gemini-3.5-flash-lite","fallback_from":null,"finish_reason":"stop"}\n\n',
          ]),
          { status: 200, headers: { "Content-Type": "text/event-stream" } }
        );
      }
      if (url.endsWith("/api/conversations/conv-rb/messages/a1/regenerate")) {
        if (regenMode === "429") {
          return new Response(
            JSON.stringify({
              detail: {
                error: "rate_limit_exceeded",
                message: "Rate limit exceeded",
                retry_after: 17,
              },
            }),
            { status: 429, headers: { "Retry-After": "17" } }
          );
        }
      }
      return new Response("Not Found", { status: 404 });
    });

    const { result } = renderHook(() => useChatSession());
    await waitFor(() => expect(result.current.personas).toHaveLength(2));

    await act(async () => {
      await result.current.sendMessage("Question 1");
    });
    expect(result.current.messages.map((m) => m.id)).toEqual(["u1", "a1"]);

    await act(async () => {
      await result.current.uploadFiles([new File(["hello"], "note.txt", { type: "text/plain" })]);
    });
    expect(result.current.pendingAttachments).toHaveLength(1);

    streamMode = "429";
    await act(async () => {
      await result.current.sendMessage("Question 2");
    });
    expect(result.current.messages.map((m) => m.id)).toEqual(["u1", "a1"]);
    expect(result.current.pendingAttachments).toHaveLength(1);
    expect(result.current.errorMessage).toContain("42 s");

    await act(async () => {
      await result.current.sendMessage("Question 1 modifiée", { replaceMessageId: "u1" });
    });
    expect(result.current.messages.map((m) => m.id)).toEqual(["u1", "a1"]);
    expect(result.current.messages[0].content).toBe("Question 1");

    regenMode = "429";
    await act(async () => {
      await result.current.regenerateReply("a1");
    });
    expect(result.current.messages.map((m) => m.id)).toEqual(["u1", "a1"]);
    expect(result.current.messages[1].content).toBe("Réponse initiale");
    expect(result.current.errorMessage).toContain("17 s");

    streamMode = "premature-eof";
    await act(async () => {
      await result.current.sendMessage("Question 3");
    });
    expect(result.current.messages).toHaveLength(4);
    expect(result.current.messages[3].content).toBe("Partiel");
    expect(result.current.messages[3].isStreaming).toBe(false);
    expect(result.current.isStreaming).toBe(false);
  });

  it("guards selectConversation against out-of-order responses and keeps isStreaming across stream handoff", async () => {
    let resolveConvA!: (res: Response) => void;
    let resolveStream2!: () => void;
    let streamCall = 0;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/models")) {
        return new Response(JSON.stringify(SAMPLE_MODELS), { status: 200 });
      }
      if (url.endsWith("/api/personas")) {
        return new Response(JSON.stringify(SAMPLE_PERSONAS), { status: 200 });
      }
      if (url.endsWith("/api/conversations") && (!init?.method || init.method === "GET")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/conversations/conv-a")) {
        return await new Promise<Response>((resolve) => {
          resolveConvA = resolve;
        });
      }
      if (url.endsWith("/api/conversations/conv-b")) {
        return new Response(
          JSON.stringify({
            id: "conv-b",
            title: "Conv B",
            persona_id: "general",
            system_prompt: null,
            model_id: "auto",
            created_at: new Date().toISOString(),
            updated_at: new Date().toISOString(),
            messages: [
              {
                id: "mb-1",
                conversation_id: "conv-b",
                role: "user",
                content: "Contenu B",
                created_at: new Date().toISOString(),
                attachments: [],
              },
            ],
          }),
          { status: 200 }
        );
      }
      if (url.endsWith("/api/conversations/conv-b/messages/stream")) {
        streamCall += 1;
        const currentCall = streamCall;
        if (currentCall === 1) {
          return await new Promise<Response>((_resolve, reject) => {
            init?.signal?.addEventListener("abort", () => {
              setTimeout(() => reject(new DOMException("Aborted", "AbortError")), 10);
            });
          });
        }
        const stream = new ReadableStream<Uint8Array>({
          start(controller) {
            const encoder = new TextEncoder();
            controller.enqueue(
              encoder.encode(
                'event: meta\ndata: {"conversation_id":"conv-b","user_message_id":"u-s2","assistant_message_id":"a-s2","model_used":"gemini-3.5-flash-lite","requested_model":"auto","fallback_from":null}\n\n'
              )
            );
            resolveStream2 = () => {
              controller.enqueue(
                encoder.encode(
                  'event: token\ndata: {"text":"OK2"}\n\nevent: done\ndata: {"conversation_id":"conv-b","message_id":"a-s2","model_used":"gemini-3.5-flash-lite","fallback_from":null,"finish_reason":"stop"}\n\n'
                )
              );
              controller.close();
            };
          },
        });
        return new Response(stream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      }
      return new Response("Not Found", { status: 404 });
    });

    const { result } = renderHook(() => useChatSession());
    await waitFor(() => expect(result.current.personas).toHaveLength(2));

    let loadAPromise!: Promise<void>;
    await act(async () => {
      loadAPromise = result.current.selectConversation("conv-a");
      await result.current.selectConversation("conv-b");
    });

    expect(result.current.activeConversationId).toBe("conv-b");
    expect(result.current.messages[0]?.content).toBe("Contenu B");

    await act(async () => {
      resolveConvA(
        new Response(
          JSON.stringify({
            id: "conv-a",
            title: "Conv A",
            persona_id: "general",
            system_prompt: null,
            model_id: "auto",
            created_at: new Date().toISOString(),
            updated_at: new Date().toISOString(),
            messages: [
              {
                id: "ma-1",
                conversation_id: "conv-a",
                role: "user",
                content: "Contenu A obsolète",
                created_at: new Date().toISOString(),
                attachments: [],
              },
            ],
          }),
          { status: 200 }
        )
      );
      await loadAPromise;
    });

    expect(result.current.activeConversationId).toBe("conv-b");
    expect(result.current.messages[0]?.content).toBe("Contenu B");

    let stream1Promise!: Promise<void>;
    let stream2Promise!: Promise<void>;
    await act(async () => {
      stream1Promise = result.current.sendMessage("Premier flux");
      result.current.stopStreaming();
      stream2Promise = result.current.sendMessage("Deuxième flux");
      await new Promise((r) => setTimeout(r, 30));
    });

    expect(result.current.isStreaming).toBe(true);

    await act(async () => {
      resolveStream2();
      await Promise.all([stream1Promise, stream2Promise]);
    });

    expect(result.current.isStreaming).toBe(false);
    expect(result.current.messages.some((m) => m.content === "OK2")).toBe(true);
  });

  it("reconciles server state without rolling back committed attachments or edits when HTTP 200 SSE errors or aborts before meta", async () => {
    const nowIso = new Date().toISOString();
    const attachment: AttachmentItem = {
      id: "att-committed",
      filename: "rapport.pdf",
      mime_type: "application/pdf",
      size_bytes: 512,
      is_image: false,
      has_extracted_text: true,
      created_at: nowIso,
    };

    let serverMessages: Array<{
      id: string;
      conversation_id: string;
      role: "user" | "assistant";
      content: string;
      created_at: string;
      attachments: AttachmentItem[];
    }> = [];
    let streamScenario: "error-before-meta" | "edit-error-before-meta" | "abort-after-open" =
      "error-before-meta";
    let notifyStreamOpened!: () => void;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/models")) {
        return new Response(JSON.stringify(SAMPLE_MODELS), { status: 200 });
      }
      if (url.endsWith("/api/personas")) {
        return new Response(JSON.stringify(SAMPLE_PERSONAS), { status: 200 });
      }
      if (url.endsWith("/api/conversations") && (!init?.method || init.method === "GET")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/files/upload") && init?.method === "POST") {
        return new Response(JSON.stringify(attachment), { status: 201 });
      }
      if (url.endsWith("/api/conversations") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            id: "conv-post",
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
      if (url.endsWith("/api/conversations/conv-post") && (!init?.method || init.method === "GET")) {
        return new Response(
          JSON.stringify({
            id: "conv-post",
            title: "Nouvelle conversation",
            persona_id: "general",
            system_prompt: null,
            model_id: "auto",
            created_at: nowIso,
            updated_at: nowIso,
            messages: serverMessages,
          }),
          { status: 200 }
        );
      }
      if (url.endsWith("/api/conversations/conv-post/messages/stream")) {
        if (streamScenario === "error-before-meta") {
          serverMessages = [
            {
              id: "u-server-1",
              conversation_id: "conv-post",
              role: "user",
              content: "Analyse ce fichier",
              created_at: nowIso,
              attachments: [attachment],
            },
          ];
          return new Response(
            createSseStream([
              'event: error\ndata: {"code":"all_models_unavailable","message":"All models rate-limited"}\n\n',
            ]),
            { status: 200, headers: { "Content-Type": "text/event-stream" } }
          );
        }
        if (streamScenario === "edit-error-before-meta") {
          serverMessages = [
            {
              id: "u-server-edited",
              conversation_id: "conv-post",
              role: "user",
              content: "Question éditée",
              created_at: nowIso,
              attachments: [attachment],
            },
          ];
          return new Response(
            createSseStream([
              'event: error\ndata: {"code":"all_models_unavailable","message":"Quota exhausted"}\n\n',
            ]),
            { status: 200, headers: { "Content-Type": "text/event-stream" } }
          );
        }
        serverMessages = [
          ...serverMessages,
          {
            id: "u-server-aborted",
            conversation_id: "conv-post",
            role: "user",
            content: "Question interrompue avant meta",
            created_at: nowIso,
            attachments: [],
          },
        ];
        const body = new ReadableStream<Uint8Array>({
          start(controller) {
            init?.signal?.addEventListener("abort", () => {
              controller.error(new DOMException("Aborted", "AbortError"));
            });
            notifyStreamOpened();
          },
        });
        return new Response(body, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      }
      if (url.endsWith("/api/conversations/conv-post/messages/a-old/regenerate")) {
        serverMessages = serverMessages.filter((m) => m.id !== "a-old");
        return new Response(
          createSseStream([
            'event: error\ndata: {"code":"all_models_unavailable","message":"Regen failed"}\n\n',
          ]),
          { status: 200, headers: { "Content-Type": "text/event-stream" } }
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    const { result } = renderHook(() => useChatSession());
    await waitFor(() => expect(result.current.personas).toHaveLength(2));

    await act(async () => {
      await result.current.uploadFiles([
        new File(["%PDF-1.4"], "rapport.pdf", { type: "application/pdf" }),
      ]);
    });
    expect(result.current.pendingAttachments).toHaveLength(1);

    await act(async () => {
      await result.current.sendMessage("Analyse ce fichier");
    });
    expect(result.current.pendingAttachments).toHaveLength(0);
    expect(result.current.messages.map((m) => m.id)).toEqual(["u-server-1"]);
    expect(result.current.errorMessage).toBe("All models rate-limited");

    streamScenario = "edit-error-before-meta";
    await act(async () => {
      await result.current.sendMessage("Question éditée", {
        replaceMessageId: "u-server-1",
        attachmentsOverride: [attachment],
      });
    });
    expect(result.current.messages.map((m) => m.id)).toEqual(["u-server-edited"]);
    expect(result.current.errorMessage).toBe("Quota exhausted");

    serverMessages = [
      ...serverMessages,
      {
        id: "a-old",
        conversation_id: "conv-post",
        role: "assistant",
        content: "Ancienne réponse",
        created_at: nowIso,
        attachments: [],
      },
    ];
    await act(async () => {
      await result.current.selectConversation("conv-post");
    });
    expect(result.current.messages.map((m) => m.id)).toEqual(["u-server-edited", "a-old"]);

    await act(async () => {
      await result.current.regenerateReply("a-old");
    });
    expect(result.current.messages.map((m) => m.id)).toEqual(["u-server-edited"]);
    expect(result.current.errorMessage).toBe("Regen failed");

    streamScenario = "abort-after-open";
    const openedPromise = new Promise<void>((resolve) => {
      notifyStreamOpened = resolve;
    });
    let abortablePromise!: Promise<void>;
    await act(async () => {
      abortablePromise = result.current.sendMessage("Question interrompue avant meta");
      await openedPromise;
      await new Promise((r) => setTimeout(r, 0));
      result.current.stopStreaming();
      await abortablePromise;
    });
    expect(result.current.messages.map((m) => m.id)).toEqual([
      "u-server-edited",
      "u-server-aborted",
    ]);
    expect(result.current.isStreaming).toBe(false);
  });

  it("blocks concurrent sendMessage and regenerateReply re-entry and prevents stale mount fetchConversations from overwriting created conversations", async () => {
    const nowIso = new Date().toISOString();
    let resolveInitialList!: (res: Response) => void;
    let resolveCreate!: (res: Response) => void;
    let createCalls = 0;
    let regenCalls = 0;
    let initialListCalls = 0;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/models")) {
        return new Response(JSON.stringify(SAMPLE_MODELS), { status: 200 });
      }
      if (url.endsWith("/api/personas")) {
        return new Response(JSON.stringify(SAMPLE_PERSONAS), { status: 200 });
      }
      if (url.endsWith("/api/conversations") && (!init?.method || init.method === "GET")) {
        initialListCalls += 1;
        if (initialListCalls === 1) {
          return await new Promise<Response>((resolve) => {
            resolveInitialList = resolve;
          });
        }
        return new Response(
          JSON.stringify([
            {
              id: "conv-once",
              title: "Nouvelle conversation",
              persona_id: "general",
              system_prompt: null,
              model_id: "auto",
              created_at: nowIso,
              updated_at: nowIso,
            },
          ]),
          { status: 200 }
        );
      }
      if (url.endsWith("/api/conversations") && init?.method === "POST") {
        createCalls += 1;
        return await new Promise<Response>((resolve, reject) => {
          init?.signal?.addEventListener("abort", () => {
            reject(new DOMException("Aborted", "AbortError"));
          });
          resolveCreate = resolve;
        });
      }
      if (url.endsWith("/api/conversations/conv-once/messages/stream")) {
        return new Response(
          createSseStream([
            'event: meta\ndata: {"conversation_id":"conv-once","user_message_id":"u-once","assistant_message_id":"a-once","model_used":"gemini-3.5-flash-lite","requested_model":"auto","fallback_from":null}\n\n',
            'event: token\ndata: {"text":"Réponse unique"}\n\n',
            'event: done\ndata: {"conversation_id":"conv-once","message_id":"a-once","model_used":"gemini-3.5-flash-lite","fallback_from":null,"finish_reason":"stop"}\n\n',
          ]),
          { status: 200, headers: { "Content-Type": "text/event-stream" } }
        );
      }
      if (url.endsWith("/api/conversations/conv-once/messages/a-once/regenerate")) {
        regenCalls += 1;
        return new Response(
          createSseStream([
            'event: meta\ndata: {"conversation_id":"conv-once","user_message_id":"u-once","assistant_message_id":"a-once-2","model_used":"gemini-3.5-flash-lite","requested_model":"auto","fallback_from":null}\n\n',
            'event: token\ndata: {"text":"Régénérée"}\n\n',
            'event: done\ndata: {"conversation_id":"conv-once","message_id":"a-once-2","model_used":"gemini-3.5-flash-lite","fallback_from":null,"finish_reason":"stop"}\n\n',
          ]),
          { status: 200, headers: { "Content-Type": "text/event-stream" } }
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    const { result } = renderHook(() => useChatSession());

    let p1!: Promise<void>;
    let p2!: Promise<void>;
    await act(async () => {
      p1 = result.current.sendMessage("Prompt double-cliqué");
      p2 = result.current.sendMessage("Prompt double-cliqué");
    });

    expect(createCalls).toBe(1);
    expect(result.current.isStreaming).toBe(true);

    await act(async () => {
      resolveCreate(
        new Response(
          JSON.stringify({
            id: "conv-once",
            title: "Nouvelle conversation",
            persona_id: "general",
            system_prompt: null,
            model_id: "auto",
            created_at: nowIso,
            updated_at: nowIso,
          }),
          { status: 201 }
        )
      );
      await Promise.all([p1, p2]);
    });

    expect(result.current.conversations.map((c) => c.id)).toEqual(["conv-once"]);

    await act(async () => {
      resolveInitialList(new Response(JSON.stringify([]), { status: 200 }));
      await new Promise((r) => setTimeout(r, 0));
    });

    expect(result.current.conversations.map((c) => c.id)).toEqual(["conv-once"]);
    expect(result.current.messages.map((m) => m.id)).toEqual(["u-once", "a-once"]);

    await act(async () => {
      const r1 = result.current.regenerateReply("a-once");
      const r2 = result.current.regenerateReply("a-once");
      await Promise.all([r1, r2]);
    });

    expect(regenCalls).toBe(1);
    expect(result.current.messages.map((m) => m.id)).toEqual(["u-once", "a-once-2"]);
  });

  it("does not re-poll conversations on re-renders and only fetches once per debounced search change", async () => {
    vi.useFakeTimers();
    const conversationListUrls: string[] = [];
    const nowIso = new Date().toISOString();

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/models")) {
        return new Response(JSON.stringify(SAMPLE_MODELS), { status: 200 });
      }
      if (url.endsWith("/api/personas")) {
        return new Response(JSON.stringify(SAMPLE_PERSONAS), { status: 200 });
      }
      if (url.includes("/api/conversations") && (!init?.method || init.method === "GET")) {
        conversationListUrls.push(url);
        return new Response(
          JSON.stringify([
            {
              id: "conv-idle",
              title: "Budget annuel",
              persona_id: "general",
              system_prompt: null,
              model_id: "auto",
              created_at: nowIso,
              updated_at: nowIso,
            },
          ]),
          { status: 200 }
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    const { result } = renderHook(() => useChatSession());

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });

    expect(result.current.personas).toHaveLength(2);
    expect(conversationListUrls).toHaveLength(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1000);
    });
    expect(conversationListUrls).toHaveLength(1);

    await act(async () => {
      await result.current.changeModel("gemini-3.8-flash");
      await vi.advanceTimersByTimeAsync(500);
    });
    expect(conversationListUrls).toHaveLength(1);

    act(() => {
      result.current.setSearchQuery("budget");
    });

    await act(async () => {
      await vi.advanceTimersByTimeAsync(179);
    });
    expect(conversationListUrls).toHaveLength(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1);
    });
    expect(conversationListUrls).toHaveLength(2);
    expect(conversationListUrls[1]).toContain("?q=budget");

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1000);
    });
    expect(conversationListUrls).toHaveLength(2);
  });
});

describe("MarkdownRenderer monochrome KaTeX error handling", () => {
  it("renders malformed LaTeX errors in monochrome ink rather than red", () => {
    const parseErrorRender = render(<MarkdownRenderer content={"$\\frac{1}{$"} />);
    const katexError = parseErrorRender.container.querySelector(".katex-error") as HTMLElement | null;
    expect(katexError).not.toBeNull();
    expect(katexError?.style.color).toBe("rgb(22, 22, 22)");

    const unknownMacroRender = render(<MarkdownRenderer content={"$\\invalidmacro{1}$"} />);
    const coloredErrorNode = unknownMacroRender.container.querySelector(
      '[style*="color"]'
    ) as HTMLElement | null;
    expect(coloredErrorNode).not.toBeNull();
    expect(coloredErrorNode?.style.color).toBe("rgb(22, 22, 22)");
    expect(unknownMacroRender.container.innerHTML).not.toContain("#cc0000");
  });
});


describe("MessageItem and Sidebar interactions", () => {
  it("supports inline user message edit and assistant regenerate actions", async () => {
    const user = userEvent.setup();
    const onEdit = vi.fn();
    const onRegenerate = vi.fn();

    render(
      <div>
        <MessageItem
          message={{
            id: "u-1",
            conversation_id: "c-1",
            role: "user",
            content: "Question initiale",
            created_at: new Date().toISOString(),
            attachments: [],
          }}
          isStreamingGlobal={false}
          onEditUserMessage={onEdit}
          onRegenerateAssistant={onRegenerate}
        />
        <MessageItem
          message={{
            id: "a-1",
            conversation_id: "c-1",
            role: "assistant",
            content: "```python\nprint('ok')\n```",
            model_used: "gemini-3.5-flash-lite",
            created_at: new Date().toISOString(),
            attachments: [],
          }}
          isStreamingGlobal={false}
          onEditUserMessage={onEdit}
          onRegenerateAssistant={onRegenerate}
        />
      </div>
    );

    await user.click(screen.getByRole("button", { name: "Modifier le message" }));
    const editArea = screen.getByLabelText("Modifier votre message");
    await user.clear(editArea);
    await user.type(editArea, "Question modifiée");
    await user.click(screen.getByRole("button", { name: "Enregistrer et relancer" }));
    expect(onEdit).toHaveBeenCalledWith("u-1", "Question modifiée", []);

    await user.click(screen.getByRole("button", { name: "Régénérer la réponse" }));
    expect(onRegenerate).toHaveBeenCalledWith("a-1");
    expect(screen.getByText("python")).toBeInTheDocument();
  });

  it("groups conversations by date and handles rename and delete in Sidebar", async () => {
    const user = userEvent.setup();
    const onRename = vi.fn();
    const onDelete = vi.fn();

    const now = new Date();
    const tenDaysAgo = new Date(now.getTime() - 10 * 24 * 60 * 60 * 1000);

    render(
      <Sidebar
        isOpen={true}
        conversations={[
          {
            id: "c-today",
            title: "Note du jour",
            persona_id: "general",
            system_prompt: null,
            model_id: "auto",
            created_at: now.toISOString(),
            updated_at: now.toISOString(),
          },
          {
            id: "c-old",
            title: "Archive ancienne",
            persona_id: "academic",
            system_prompt: null,
            model_id: "auto",
            created_at: tenDaysAgo.toISOString(),
            updated_at: tenDaysAgo.toISOString(),
          },
        ]}
        activeConversationId="c-today"
        searchQuery=""
        onSearchChange={vi.fn()}
        onNewChat={vi.fn()}
        onSelectConversation={vi.fn()}
        onRenameConversation={onRename}
        onDeleteConversation={onDelete}
        onClose={vi.fn()}
      />
    );

    expect(screen.getByText("Today")).toBeInTheDocument();
    expect(screen.getByText("Older")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Renommer Note du jour" }));
    const titleInput = screen.getByLabelText("Nouveau titre de la conversation");
    await user.clear(titleInput);
    await user.type(titleInput, "Synthèse mise à jour{Enter}");
    expect(onRename).toHaveBeenCalledWith("c-today", "Synthèse mise à jour");

    await user.click(screen.getByRole("button", { name: "Supprimer Archive ancienne" }));
    expect(onDelete).toHaveBeenCalledWith("c-old");
  });

  it("displays discreet model, fallback, and TTFT telemetry under assistant messages", () => {
    render(
      <div>
        <MessageItem
          message={{
            id: "a-normal",
            conversation_id: "c-1",
            role: "assistant",
            content: "Réponse directe",
            model_used: "gemini-3.5-flash-lite",
            ttft_ms: 420,
            created_at: new Date().toISOString(),
            attachments: [],
          }}
          isStreamingGlobal={false}
          onEditUserMessage={vi.fn()}
          onRegenerateAssistant={vi.fn()}
        />
        <MessageItem
          message={{
            id: "a-fallback",
            conversation_id: "c-1",
            role: "assistant",
            content: "Réponse en repli",
            model_used: "gemma-4-31b-it",
            fallback_from: "gemini-3.5-flash-lite",
            ttft_ms: 610,
            created_at: new Date().toISOString(),
            attachments: [],
          }}
          isStreamingGlobal={false}
          onEditUserMessage={vi.fn()}
          onRegenerateAssistant={vi.fn()}
        />
      </div>
    );

    const telemetryItems = screen.getAllByTestId("assistant-telemetry");
    expect(telemetryItems[0]).toHaveTextContent("gemini-3.5-flash-lite · 420 ms");
    expect(telemetryItems[1]).toHaveTextContent("fallback → gemma-4-31b-it · 610 ms");
  });
});

describe("Conversation export helpers and TopBar export triggers", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("slugifies French titles and builds clean Markdown transcripts", () => {
    expect(slugifyTitle("Note de synthèse — IA & État (2026) !")).toBe(
      "note-de-synthese-ia-etat-2026"
    );
    expect(slugifyTitle("   ")).toBe("conversation");

    const exportedAt = new Date("2026-06-15T10:30:00.000Z");
    const markdown = buildConversationMarkdown({
      title: "Synthèse Architecture",
      personaName: "Ingénieur IA & Code",
      modelId: "auto",
      exportedAt,
      messages: [
        {
          id: "u-1",
          conversation_id: "c-1",
          role: "user",
          content: "Peux-tu résumer le pipeline SSE ?",
          created_at: "2026-06-15T10:29:00.000Z",
          attachments: [
            {
              id: "att-1",
              filename: "architecture.pdf",
              mime_type: "application/pdf",
              size_bytes: 2048,
              is_image: false,
              has_extracted_text: true,
              created_at: "2026-06-15T10:29:00.000Z",
            },
          ],
        },
        {
          id: "a-1",
          conversation_id: "c-1",
          role: "assistant",
          content: "Le backend FastAPI diffuse les jetons en SSE.",
          model_used: "gemma-4-31b-it",
          fallback_from: "gemini-3.5-flash-lite",
          ttft_ms: 480,
          created_at: "2026-06-15T10:29:02.000Z",
          attachments: [],
        },
      ],
    });

    expect(markdown).toContain("# Synthèse Architecture");
    expect(markdown).toContain("**Persona** : Ingénieur IA & Code");
    expect(markdown).toContain("2026-06-15 10:30:00 UTC");
    expect(markdown).toContain("`architecture.pdf` (2.0 KB)");
    expect(markdown).toContain("## Marianne (fallback → gemma-4-31b-it · 480 ms)");
    expect(markdown).toContain("Le backend FastAPI diffuse les jetons en SSE.");
  });

  it("downloads a .md blob with deferred object URL revocation and wires TopBar export & print buttons", async () => {
    vi.useFakeTimers();
    const createObjectURL = vi.fn(() => "blob:mock-url");
    const revokeObjectURL = vi.fn();
    Object.defineProperty(URL, "createObjectURL", { value: createObjectURL, configurable: true });
    Object.defineProperty(URL, "revokeObjectURL", { value: revokeObjectURL, configurable: true });
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});

    const filename = downloadConversationMarkdown({
      title: "Compte-rendu Réunion",
      messages: [
        {
          id: "u-1",
          conversation_id: "c-1",
          role: "user",
          content: "Bonjour",
          created_at: "2026-06-15T10:29:00.000Z",
          attachments: [],
        },
      ],
    });

    expect(filename).toBe("compte-rendu-reunion.md");
    expect(createObjectURL).toHaveBeenCalledTimes(1);
    expect(clickSpy).toHaveBeenCalledTimes(1);
    expect(revokeObjectURL).not.toHaveBeenCalled();

    vi.advanceTimersByTime(1000);
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:mock-url");

    revokeObjectURL.mockClear();
    clickSpy.mockImplementationOnce(() => {
      throw new Error("click failed");
    });
    expect(() =>
      downloadConversationMarkdown({
        title: "Échec clic",
        messages: [],
      })
    ).toThrow("click failed");
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:mock-url");

    vi.useRealTimers();

    const user = userEvent.setup();
    const onExportMarkdown = vi.fn();
    const onPrint = vi.fn();
    render(
      <TopBar
        isSidebarOpen={true}
        onOpenSidebar={vi.fn()}
        modelsCatalog={SAMPLE_MODELS}
        personas={SAMPLE_PERSONAS}
        selectedModelId="auto"
        selectedPersonaId="general"
        customSystemPrompt=""
        fallbackNotice={null}
        onSelectModel={vi.fn()}
        onSelectPersona={vi.fn()}
        onSaveSystemPrompt={vi.fn()}
        canExport={true}
        onExportMarkdown={onExportMarkdown}
        onPrint={onPrint}
      />
    );

    await user.click(screen.getByRole("button", { name: "Exporter en Markdown" }));
    expect(onExportMarkdown).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole("button", { name: "Imprimer ou enregistrer en PDF" }));
    expect(onPrint).toHaveBeenCalledTimes(1);
  });
});

describe("Monochrome theme toggle, keyboard shortcuts, and cold-start recovery", () => {
  beforeEach(() => {
    window.localStorage.clear();
    document.documentElement.removeAttribute("data-theme");
    resetClientIdCache();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    Reflect.deleteProperty(window, "matchMedia");
  });

  function mockHealthyBackend() {
    return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/health")) {
        return new Response(
          JSON.stringify({ status: "ok", service: "marianne-chat", api_key_configured: true }),
          { status: 200 }
        );
      }
      if (url.endsWith("/api/models")) {
        return new Response(JSON.stringify(SAMPLE_MODELS), { status: 200 });
      }
      if (url.endsWith("/api/personas")) {
        return new Response(JSON.stringify(SAMPLE_PERSONAS), { status: 200 });
      }
      if (url.includes("/api/conversations")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/knowledge")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      return new Response("Not Found", { status: 404 });
    });
  }

  it("toggles monochrome Light/Dark theme, persists to localStorage, and respects prefers-color-scheme", async () => {
    const user = userEvent.setup();
    mockHealthyBackend();

    Object.defineProperty(window, "matchMedia", {
      writable: true,
      configurable: true,
      value: vi.fn().mockImplementation((query: string) => ({
        matches: query === "(prefers-color-scheme: dark)",
        media: query,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        addListener: vi.fn(),
        removeListener: vi.fn(),
        dispatchEvent: vi.fn(),
      })),
    });

    const firstRender = render(<App />);
    await waitFor(() => {
      expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    });

    const toLightBtn = screen.getByRole("button", { name: "Activer le thème clair" });
    expect(toLightBtn).toHaveAttribute("aria-pressed", "true");

    await user.click(toLightBtn);
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("light");

    firstRender.unmount();

    render(<App />);
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
    await user.click(screen.getByRole("button", { name: "Activer le thème sombre" }));
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("dark");
  });

  it("opens collapsed sidebar and focuses search on Ctrl/Cmd+K, closes Prompt drawer on Esc, and omits removed Architecture button", async () => {
    const user = userEvent.setup();
    mockHealthyBackend();

    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Prompt système/i })).toBeInTheDocument();
    });
    expect(screen.queryByRole("button", { name: "Architecture" })).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Replier la barre latérale" }));
    expect(screen.queryByLabelText("Rechercher dans les conversations")).not.toBeInTheDocument();

    fireEvent.keyDown(window, { key: "k", ctrlKey: true, shiftKey: true });
    fireEvent.keyDown(window, { key: "k", ctrlKey: true, altKey: true });
    expect(screen.queryByLabelText("Rechercher dans les conversations")).not.toBeInTheDocument();

    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    const searchInput = await screen.findByLabelText("Rechercher dans les conversations");
    expect(searchInput).toHaveFocus();

    await user.click(screen.getByRole("button", { name: /Prompt système/i }));
    expect(screen.getByLabelText("Prompt système personnalisé")).toBeInTheDocument();

    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    expect(screen.queryByLabelText("Prompt système personnalisé")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Rechercher dans les conversations")).toHaveFocus();

    await user.click(screen.getByRole("button", { name: /Prompt système/i }));
    expect(screen.getByLabelText("Prompt système personnalisé")).toBeInTheDocument();

    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByLabelText("Prompt système personnalisé")).not.toBeInTheDocument();
  });

  it("preserves the active conversation title for export and print when sidebar search filters it out", async () => {
    const user = userEvent.setup();
    const nowIso = new Date().toISOString();
    const activeConv = {
      id: "conv-title-keep",
      title: "Architecture FastAPI",
      persona_id: "general",
      system_prompt: null,
      model_id: "auto",
      created_at: nowIso,
      updated_at: nowIso,
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/models")) {
        return new Response(JSON.stringify(SAMPLE_MODELS), { status: 200 });
      }
      if (url.endsWith("/api/personas")) {
        return new Response(JSON.stringify(SAMPLE_PERSONAS), { status: 200 });
      }
      if (url.includes("/api/conversations?q=")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/conversations/conv-title-keep")) {
        return new Response(
          JSON.stringify({
            ...activeConv,
            messages: [
              {
                id: "m-1",
                conversation_id: activeConv.id,
                role: "user",
                content: "Explique SSE",
                created_at: nowIso,
                attachments: [],
              },
            ],
          }),
          { status: 200 }
        );
      }
      if (url.endsWith("/api/conversations")) {
        return new Response(JSON.stringify([activeConv]), { status: 200 });
      }
      if (url.endsWith("/api/knowledge")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      return new Response("Not Found", { status: 404 });
    });

    let exportedFilename = "";
    const createObjectURL = vi.fn(() => "blob:search-export");
    const revokeObjectURL = vi.fn();
    Object.defineProperty(URL, "createObjectURL", { value: createObjectURL, configurable: true });
    Object.defineProperty(URL, "revokeObjectURL", { value: revokeObjectURL, configurable: true });
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {
      const anchor = document.querySelector("a[download]") as HTMLAnchorElement | null;
      exportedFilename = anchor?.download ?? "";
    });

    const { container } = render(<App />);
    await user.click(await screen.findByRole("button", { name: "Architecture FastAPI" }));
    expect(await screen.findByText("Explique SSE")).toBeInTheDocument();

    const searchInput = screen.getByLabelText("Rechercher dans les conversations");
    await user.type(searchInput, "introuvable");
    await screen.findByText("Aucune conversation trouvée.");

    const printHeader = container.querySelector(".mc-print-header");
    expect(printHeader).toHaveTextContent("Architecture FastAPI");

    await user.click(screen.getByRole("button", { name: "Exporter en Markdown" }));
    expect(exportedFilename).toBe("architecture-fastapi.md");
  });

  it("shows wake-up banner on transient 503 cold start and recovers automatically without raw errors", async () => {
    vi.useFakeTimers();
    let healthCalls = 0;
    let allowRecovery = false;
    const conversationUrls: string[] = [];
    const nowIso = new Date().toISOString();
    const matchingConv = {
      id: "conv-budget",
      title: "Budget 2026",
      persona_id: "general",
      system_prompt: null,
      model_id: "auto",
      created_at: nowIso,
      updated_at: nowIso,
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/health")) {
        healthCalls += 1;
        if (!allowRecovery) {
          return new Response("Service Unavailable", { status: 503 });
        }
        return new Response(
          JSON.stringify({ status: "ok", service: "marianne-chat", api_key_configured: true }),
          { status: 200 }
        );
      }
      if (url.endsWith("/api/models")) {
        if (!allowRecovery) {
          return new Response("Service Unavailable", { status: 503 });
        }
        return new Response(JSON.stringify(SAMPLE_MODELS), { status: 200 });
      }
      if (url.endsWith("/api/personas")) {
        if (!allowRecovery) {
          return new Response("Service Unavailable", { status: 503 });
        }
        return new Response(JSON.stringify(SAMPLE_PERSONAS), { status: 200 });
      }
      if (url.includes("/api/conversations")) {
        conversationUrls.push(url);
        if (!allowRecovery) {
          return new Response("Service Unavailable", { status: 503 });
        }
        return new Response(
          JSON.stringify(url.includes("?q=budget") ? [matchingConv] : []),
          { status: 200 }
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    const { result } = renderHook(() => useChatSession());

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });

    expect(result.current.isWakingBackend).toBe(true);
    expect(result.current.errorMessage).toBeNull();
    expect(healthCalls).toBe(0);
    expect(conversationUrls).toHaveLength(1);

    act(() => {
      result.current.setSearchQuery("budget");
    });

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1500);
    });

    expect(result.current.isWakingBackend).toBe(true);
    expect(result.current.errorMessage).toBeNull();
    expect(healthCalls).toBe(1);
    expect(conversationUrls).toHaveLength(1);

    allowRecovery = true;

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2500);
    });

    expect(result.current.isWakingBackend).toBe(false);
    expect(result.current.personas).toHaveLength(2);
    expect(result.current.errorMessage).toBeNull();
    expect(healthCalls).toBe(2);
    expect(conversationUrls[conversationUrls.length - 1]).toContain("?q=budget");
    expect(result.current.conversations.map((c) => c.id)).toEqual(["conv-budget"]);
  });

  it("displays the calm wake-up banner in App, disables submission during wake-up, and reconciles search on recovery", async () => {
    let healthCalls = 0;
    let resolveModels!: (res: Response) => void;
    let resolvePersonas!: (res: Response) => void;
    let resolveConvs!: (res: Response) => void;
    const conversationUrls: string[] = [];
    const nowIso = new Date().toISOString();
    const filteredConv = {
      id: "conv-filtered",
      title: "Budget filtré",
      persona_id: "general",
      system_prompt: null,
      model_id: "auto",
      created_at: nowIso,
      updated_at: nowIso,
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/health")) {
        healthCalls += 1;
        return new Response(JSON.stringify({ status: "ok", service: "marianne-chat" }), {
          status: 200,
        });
      }
      if (url.endsWith("/api/models")) {
        return await new Promise<Response>((resolve) => {
          resolveModels = resolve;
        });
      }
      if (url.endsWith("/api/personas")) {
        return await new Promise<Response>((resolve) => {
          resolvePersonas = resolve;
        });
      }
      if (url.includes("/api/conversations")) {
        conversationUrls.push(url);
        if (url.includes("?q=budget")) {
          return new Response(JSON.stringify([filteredConv]), { status: 200 });
        }
        return await new Promise<Response>((resolve) => {
          resolveConvs = resolve;
        });
      }
      if (url.endsWith("/api/knowledge")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      return new Response("Not Found", { status: 404 });
    });

    vi.useFakeTimers();
    render(<App />);

    expect(screen.queryByText(/Réveil du serveur/i)).not.toBeInTheDocument();

    await act(async () => {
      vi.advanceTimersByTime(1600);
    });

    expect(healthCalls).toBe(0);
    expect(screen.getByText(/Réveil du serveur/i)).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();

    const searchInput = screen.getByLabelText("Rechercher dans les conversations");
    fireEvent.change(searchInput, { target: { value: "budget" } });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300);
    });
    expect(conversationUrls).toHaveLength(1);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();

    const textarea = screen.getByLabelText("Message à envoyer");
    fireEvent.change(textarea, { target: { value: "Question en attente" } });
    expect(screen.getByRole("button", { name: "Envoyer le message" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Joindre un fichier" })).toBeDisabled();
    expect(
      screen.getByRole("button", { name: /Note de synthèse structurée/i })
    ).toBeDisabled();

    fireEvent.keyDown(textarea, { key: "Enter" });
    expect(textarea).toHaveValue("Question en attente");

    await act(async () => {
      resolveModels(new Response(JSON.stringify(SAMPLE_MODELS), { status: 200 }));
      resolvePersonas(new Response(JSON.stringify(SAMPLE_PERSONAS), { status: 200 }));
      resolveConvs(new Response(JSON.stringify([]), { status: 200 }));
      await vi.advanceTimersByTimeAsync(0);
    });

    expect(screen.queryByText(/Réveil du serveur/i)).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Envoyer le message" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Joindre un fichier" })).toBeEnabled();
    expect(
      screen.getByRole("button", { name: /Note de synthèse structurée/i })
    ).toBeEnabled();
    expect(screen.getByRole("button", { name: "Budget filtré" })).toBeInTheDocument();
    expect(conversationUrls[conversationUrls.length - 1]).toContain("?q=budget");
  });
});

describe("Attachment thumbnails, monochrome lightbox, and document preview modal", () => {
  beforeEach(() => {
    window.localStorage.clear();
    resetClientIdCache();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders image thumbnails in MessageItem, opens monochrome lightbox in App, closes on Esc, and revokes blob URLs", async () => {
    const user = userEvent.setup();
    const nowIso = new Date().toISOString();
    let urlCounter = 0;
    const createObjectURL = vi.fn(() => {
      urlCounter += 1;
      return `blob:img-${urlCounter}`;
    });
    const revokeObjectURL = vi.fn();
    Object.defineProperty(URL, "createObjectURL", { value: createObjectURL, configurable: true });
    Object.defineProperty(URL, "revokeObjectURL", { value: revokeObjectURL, configurable: true });

    const imgAttachment: AttachmentItem = {
      id: "att-img-1",
      filename: "schema-reseau.png",
      mime_type: "image/png",
      size_bytes: 4096,
      is_image: true,
      has_extracted_text: false,
      created_at: nowIso,
    };

    const convSummary = {
      id: "conv-att",
      title: "Analyse schéma",
      persona_id: "general",
      system_prompt: null,
      model_id: "auto",
      created_at: nowIso,
      updated_at: nowIso,
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/models")) {
        return new Response(JSON.stringify(SAMPLE_MODELS), { status: 200 });
      }
      if (url.endsWith("/api/personas")) {
        return new Response(JSON.stringify(SAMPLE_PERSONAS), { status: 200 });
      }
      if (url.endsWith("/api/conversations")) {
        return new Response(JSON.stringify([convSummary]), { status: 200 });
      }
      if (url.endsWith("/api/conversations/conv-att")) {
        return new Response(
          JSON.stringify({
            ...convSummary,
            messages: [
              {
                id: "m-img",
                conversation_id: convSummary.id,
                role: "user",
                content: "Décris ce schéma.",
                created_at: nowIso,
                attachments: [imgAttachment],
              },
            ],
          }),
          { status: 200 }
        );
      }
      if (url.endsWith("/api/files/att-img-1/content")) {
        return new Response("fake-png", {
          status: 200,
          headers: { "Content-Type": "image/png" },
        });
      }
      if (url.endsWith("/api/knowledge")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      return new Response("Not Found", { status: 404 });
    });

    const rendered = render(<App />);
    await user.click(await screen.findByRole("button", { name: "Analyse schéma" }));

    const thumbImg = await screen.findByRole("img", { name: "schema-reseau.png" });
    expect(thumbImg).toHaveAttribute("src", "blob:img-1");

    await user.click(screen.getByRole("button", { name: "Aperçu de schema-reseau.png" }));
    const dialog = await screen.findByRole("dialog", { name: "schema-reseau.png" });
    expect(dialog).toBeInTheDocument();

    await waitFor(() => {
      expect(dialog.querySelector("img")).toHaveAttribute("src", "blob:img-2");
    });

    expect(screen.getByRole("link", { name: /Ouvrir dans un nouvel onglet/i })).toHaveAttribute(
      "href",
      "blob:img-2"
    );
    const downloadLink = screen.getByRole("link", { name: /Télécharger/i });
    expect(downloadLink).toHaveAttribute("href", "blob:img-2");
    expect(downloadLink).toHaveAttribute("download", "schema-reseau.png");

    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog", { name: "schema-reseau.png" })).not.toBeInTheDocument();
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:img-2");

    rendered.unmount();
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:img-1");
  });

  it("falls back gracefully without broken img when an image thumbnail returns 404", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ detail: "Attachment file is no longer available on disk." }), {
        status: 404,
      })
    );

    const expiredImage: AttachmentItem = {
      id: "att-expired-img",
      filename: "photo-expiree.webp",
      mime_type: "image/webp",
      size_bytes: 1024,
      is_image: true,
      has_extracted_text: false,
      created_at: new Date().toISOString(),
    };

    const { container } = render(
      <MessageItem
        message={{
          id: "m-exp",
          conversation_id: "c-1",
          role: "user",
          content: "Image expirée",
          created_at: new Date().toISOString(),
          attachments: [expiredImage],
        }}
        isStreamingGlobal={false}
        onEditUserMessage={vi.fn()}
        onRegenerateAssistant={vi.fn()}
      />
    );

    await waitFor(() => {
      expect(screen.getByText("Fichier indisponible")).toBeInTheDocument();
    });
    expect(container.querySelector("img")).toBeNull();
  });

  it("previews PDF via same-origin blob iframe and TXT via blob text with download/new-tab links", async () => {
    const createObjectURL = vi.fn(() => "blob:doc-url");
    const revokeObjectURL = vi.fn();
    Object.defineProperty(URL, "createObjectURL", { value: createObjectURL, configurable: true });
    Object.defineProperty(URL, "revokeObjectURL", { value: revokeObjectURL, configurable: true });

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/files/att-pdf-1/content")) {
        return new Response("%PDF-1.4", {
          status: 200,
          headers: { "Content-Type": "application/pdf" },
        });
      }
      if (url.endsWith("/api/files/att-txt-1/content")) {
        return new Response("Ligne A\nLigne B", {
          status: 200,
          headers: { "Content-Type": "text/plain" },
        });
      }
      return new Response("Not Found", { status: 404 });
    });

    const pdfAttachment: AttachmentItem = {
      id: "att-pdf-1",
      filename: "circulaire-2026.pdf",
      mime_type: "application/pdf",
      size_bytes: 8192,
      is_image: false,
      has_extracted_text: true,
      created_at: new Date().toISOString(),
    };

    const txtAttachment: AttachmentItem = {
      id: "att-txt-1",
      filename: "notes-reunion.txt",
      mime_type: "text/plain",
      size_bytes: 256,
      is_image: false,
      has_extracted_text: true,
      created_at: new Date().toISOString(),
    };

    const onClose = vi.fn();
    const { rerender } = render(
      <AttachmentPreviewModal attachment={pdfAttachment} onClose={onClose} />
    );

    const iframe = await screen.findByTitle("circulaire-2026.pdf");
    expect(iframe.tagName).toBe("IFRAME");
    expect(iframe).toHaveAttribute("src", "blob:doc-url");
    expect(screen.getByRole("link", { name: /Ouvrir dans un nouvel onglet/i })).toHaveAttribute(
      "href",
      "blob:doc-url"
    );
    expect(screen.getByRole("link", { name: /Télécharger/i })).toHaveAttribute(
      "download",
      "circulaire-2026.pdf"
    );

    rerender(<AttachmentPreviewModal attachment={txtAttachment} onClose={onClose} />);
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:doc-url");
    expect(await screen.findByText(/Ligne A/)).toBeInTheDocument();
    expect(screen.getByText(/Ligne B/)).toBeInTheDocument();
  });

  it("falls back to /api/files/{id}/text extracted text when a PDF has expired on ephemeral disk", async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/files/att-pdf-exp/content")) {
        return new Response(
          JSON.stringify({ detail: "Attachment file is no longer available on disk." }),
          { status: 404 }
        );
      }
      if (url.endsWith("/api/files/att-pdf-exp/text")) {
        return new Response(
          JSON.stringify({
            id: "att-pdf-exp",
            filename: "rapport-archive.pdf",
            mime_type: "application/pdf",
            extracted_text: "[Page 1]\nSynthèse budgétaire conservée en base.",
            available_on_disk: false,
          }),
          { status: 200 }
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    const expiredPdf: AttachmentItem = {
      id: "att-pdf-exp",
      filename: "rapport-archive.pdf",
      mime_type: "application/pdf",
      size_bytes: 12000,
      is_image: false,
      has_extracted_text: true,
      created_at: new Date().toISOString(),
    };

    const onClose = vi.fn();
    render(<AttachmentPreviewModal attachment={expiredPdf} onClose={onClose} />);

    expect(
      await screen.findByText(
        "Le fichier original a expiré sur le serveur — aperçu du texte extrait :"
      )
    ).toBeInTheDocument();
    expect(screen.getByText(/Synthèse budgétaire conservée en base\./)).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /Télécharger/i })).not.toBeInTheDocument();
    expect(
      screen.queryByRole("link", { name: /Ouvrir dans un nouvel onglet/i })
    ).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Fermer l'aperçu" }));
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
