import { act, render, renderHook, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Composer } from "../components/Composer";
import { MessageItem } from "../components/MessageItem";
import { Sidebar } from "../components/Sidebar";
import { TopBar } from "../components/TopBar";
import { useChatSession } from "../hooks/useChatSession";
import { resetClientIdCache } from "../lib/clientId";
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
    expect(result.current.fallbackNotice).toEqual({
      modelUsed: "gemma-4-31b-it",
      fallbackFrom: "gemini-3.5-flash-lite",
    });
    expect(capturedHeaders.every((h) => Boolean(h["x-client-id"]))).toBe(true);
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
});
