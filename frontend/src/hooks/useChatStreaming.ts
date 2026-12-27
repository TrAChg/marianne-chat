import { useCallback, type MutableRefObject } from "react";
import {
  createConversation,
  regenerateConversationMessage,
  streamConversationMessage,
} from "../lib/api";
import type { AttachmentItem, ChatMessage, FallbackNotice, RetrievalMode } from "../types/chat";
import { formatApiError, runManagedStream, type ManagedStreamConfig } from "./streamHelpers";
import type { SessionStateRefs, SessionStateSetters } from "./useConversationActions";

export interface UseChatStreamingParams {
  activeConversationId: string | null;
  selectedModelId: string;
  selectedPersonaId: string;
  customSystemPrompt: string;
  pendingAttachments: AttachmentItem[];
  messagesRef: MutableRefObject<ChatMessage[]>;
  fallbackNoticeRef: MutableRefObject<FallbackNotice | null>;
  refs: SessionStateRefs;
  setters: SessionStateSetters;
  reconcileConversationMessages: (
    targetConversationId: string,
    expectedLoadSeq: number,
    expectedStreamSeq: number
  ) => Promise<void>;
  refreshConversations: (query?: string) => Promise<void>;
}

interface SendMessageOptions {
  replaceMessageId?: string;
  attachmentsOverride?: AttachmentItem[];
  useRag?: boolean;
  retrievalMode?: RetrievalMode;
}

interface RegenerateReplyOptions {
  useRag?: boolean;
  retrievalMode?: RetrievalMode;
}

function resolvePayloadRetrievalMode(
  retrievalMode?: RetrievalMode,
  useRag?: boolean
): RetrievalMode {
  if (retrievalMode !== undefined) return retrievalMode;
  return useRag === false ? "off" : "graphrag";
}

function acquireStreamSlot(params: UseChatStreamingParams) {
  const controller = new AbortController();
  params.refs.abortControllerRef.current = controller;
  params.refs.isStreamingRef.current = true;
  const myStreamSeq = ++params.refs.streamSeqRef.current;
  const isCurrentStream = () => params.refs.streamSeqRef.current === myStreamSeq;
  params.setters.setIsStreaming(true);
  params.setters.setErrorMessage(null);
  return { controller, myStreamSeq, isCurrentStream };
}

function releaseStreamSlot(params: UseChatStreamingParams, controller: AbortController): void {
  if (params.refs.abortControllerRef.current === controller) {
    params.refs.abortControllerRef.current = null;
    params.refs.isStreamingRef.current = false;
    params.setters.setIsStreaming(false);
  }
}

function createSharedStreamFields(params: UseChatStreamingParams) {
  return {
    setMessages: params.setters.setMessages,
    setFallbackNotice: params.setters.setFallbackNotice,
    setErrorMessage: params.setters.setErrorMessage,
    setConversations: params.setters.setConversations,
    setActiveConversationTitle: params.setters.setActiveConversationTitle,
    activeConversationIdRef: params.refs.activeConversationIdRef,
    listSeqRef: params.refs.listSeqRef,
    reconcileConversationMessages: params.reconcileConversationMessages,
    refreshConversations: params.refreshConversations,
  };
}

async function createInitialConversation(
  params: UseChatStreamingParams,
  controller: AbortController,
  sessionLoadSeq: number,
  isCurrentStream: () => boolean
): Promise<string | null> {
  try {
    const created = await createConversation(
      {
        persona_id: params.selectedPersonaId,
        model_id: params.selectedModelId,
        system_prompt: params.customSystemPrompt.trim() || null,
      },
      controller.signal
    );
    if (params.refs.loadSeqRef.current !== sessionLoadSeq || !isCurrentStream()) {
      return null;
    }
    params.refs.activeConversationIdRef.current = created.id;
    params.setters.setActiveConversationId(created.id);
    params.setters.setActiveConversationTitle(created.title);
    params.refs.listSeqRef.current += 1;
    params.setters.setConversations((prev) => [created, ...prev]);
    return created.id;
  } catch (err) {
    if (isCurrentStream() && !(err instanceof DOMException && err.name === "AbortError")) {
      params.setters.setErrorMessage(
        formatApiError(err, "Impossible de créer la conversation.")
      );
    }
    return null;
  }
}

function appendOptimisticExchange(
  conversationId: string,
  content: string,
  usedAttachments: AttachmentItem[],
  replaceMessageId: string | undefined,
  setMessages: SessionStateSetters["setMessages"]
): { tempUserId: string; tempAssistantId: string } {
  const tempUserId = `temp-user-${Date.now()}`;
  const tempAssistantId = `temp-assistant-${Date.now()}`;
  const nowIso = new Date().toISOString();

  const optimisticUser: ChatMessage = {
    id: tempUserId,
    conversation_id: conversationId,
    role: "user",
    content,
    created_at: nowIso,
    attachments: usedAttachments,
  };
  const optimisticAssistant: ChatMessage = {
    id: tempAssistantId,
    conversation_id: conversationId,
    role: "assistant",
    content: "",
    created_at: nowIso,
    attachments: [],
    isStreaming: true,
  };

  setMessages((prev) => {
    if (!replaceMessageId) return [...prev, optimisticUser, optimisticAssistant];
    const idx = prev.findIndex((m) => m.id === replaceMessageId);
    const base = idx >= 0 ? prev.slice(0, idx) : prev;
    return [...base, optimisticUser, optimisticAssistant];
  });

  return { tempUserId, tempAssistantId };
}

async function performSendMessage(
  rawContent: string,
  options: SendMessageOptions | undefined,
  params: UseChatStreamingParams
): Promise<void> {
  const content = rawContent.trim();
  if (!content || params.refs.isStreamingRef.current) return;

  const { controller, myStreamSeq, isCurrentStream } = acquireStreamSlot(params);
  const usedAttachments = options?.attachmentsOverride ?? params.pendingAttachments;
  const sessionLoadSeq = params.refs.loadSeqRef.current;

  try {
    const conversationId =
      params.activeConversationId ??
      (await createInitialConversation(params, controller, sessionLoadSeq, isCurrentStream));
    if (!conversationId) return;

    const previousMessages = params.messagesRef.current;
    const previousFallbackNotice = params.fallbackNoticeRef.current;
    if (!options?.attachmentsOverride) params.setters.setPendingAttachments([]);
    params.setters.setFallbackNotice(null);

    const { tempUserId, tempAssistantId } = appendOptimisticExchange(
      conversationId,
      content,
      usedAttachments,
      options?.replaceMessageId,
      params.setters.setMessages
    );

    const config: ManagedStreamConfig = {
      ...createSharedStreamFields(params),
      conversationId,
      tempAssistantId,
      tempUserId,
      includeTitleHandler: true,
      sessionLoadSeq,
      myStreamSeq,
      previousMessages,
      previousFallbackNotice,
      prematureEofMessage: "Le flux de réponse s'est terminé prématurément.",
      networkErrorMessage: "Erreur réseau pendant la génération.",
      isCurrentStream,
      onRollbackBeforeOpen: () => {
        if (!options?.attachmentsOverride && usedAttachments.length > 0) {
          params.setters.setPendingAttachments((prev) => [...usedAttachments, ...prev]);
        }
      },
      execute: (handlers) => {
        const mode = resolvePayloadRetrievalMode(options?.retrievalMode, options?.useRag);
        return streamConversationMessage(
          conversationId,
          {
            content,
            attachment_ids: usedAttachments.map((a) => a.id),
            model_id: params.selectedModelId,
            persona_id: params.selectedPersonaId,
            system_prompt: params.customSystemPrompt.trim() || null,
            replace_message_id: options?.replaceMessageId ?? null,
            use_rag: mode !== "off",
            retrieval_mode: mode,
          },
          handlers,
          controller.signal
        );
      },
    };
    await runManagedStream(config);
  } finally {
    releaseStreamSlot(params, controller);
  }
}

async function performRegenerateReply(
  assistantMessageId: string,
  options: RegenerateReplyOptions | undefined,
  params: UseChatStreamingParams
): Promise<void> {
  const conversationId = params.activeConversationId;
  if (!conversationId || params.refs.isStreamingRef.current) return;

  const { controller, myStreamSeq, isCurrentStream } = acquireStreamSlot(params);
  const sessionLoadSeq = params.refs.loadSeqRef.current;
  const previousMessages = params.messagesRef.current;
  const previousFallbackNotice = params.fallbackNoticeRef.current;
  params.setters.setFallbackNotice(null);

  const tempAssistantId = `temp-regen-${Date.now()}`;
  const nowIso = new Date().toISOString();
  params.setters.setMessages((prev) => {
    const idx = prev.findIndex((m) => m.id === assistantMessageId);
    const kept = idx >= 0 ? prev.slice(0, idx) : prev;
    return [
      ...kept,
      {
        id: tempAssistantId,
        conversation_id: conversationId,
        role: "assistant",
        content: "",
        created_at: nowIso,
        attachments: [],
        isStreaming: true,
      },
    ];
  });

  try {
    await runManagedStream({
      ...createSharedStreamFields(params),
      conversationId,
      tempAssistantId,
      sessionLoadSeq,
      myStreamSeq,
      previousMessages,
      previousFallbackNotice,
      prematureEofMessage: "Le flux de régénération s'est terminé prématurément.",
      networkErrorMessage: "Erreur pendant la régénération.",
      isCurrentStream,
      execute: (handlers) => {
        const mode = resolvePayloadRetrievalMode(options?.retrievalMode, options?.useRag);
        return regenerateConversationMessage(
          conversationId,
          assistantMessageId,
          {
            model_id: params.selectedModelId,
            persona_id: params.selectedPersonaId,
            system_prompt: params.customSystemPrompt.trim() || null,
            use_rag: mode !== "off",
            retrieval_mode: mode,
          },
          handlers,
          controller.signal
        );
      },
    });
  } finally {
    releaseStreamSlot(params, controller);
  }
}

export function useChatStreaming(params: UseChatStreamingParams) {
  const { refs, setters } = params;

  const stopStreaming = useCallback(() => {
    refs.abortControllerRef.current?.abort();
    refs.abortControllerRef.current = null;
    refs.isStreamingRef.current = false;
    setters.setIsStreaming(false);
    setters.setMessages((prev) =>
      prev
        .map((m) => (m.isStreaming ? { ...m, isStreaming: false } : m))
        .filter((m) => !(m.role === "assistant" && !m.content))
    );
  }, [refs, setters]);

  const sendMessage = useCallback(
    (rawContent: string, options?: SendMessageOptions) =>
      performSendMessage(rawContent, options, params),
    [params]
  );

  const regenerateReply = useCallback(
    (assistantMessageId: string, options?: RegenerateReplyOptions) =>
      performRegenerateReply(assistantMessageId, options, params),
    [params]
  );

  return { stopStreaming, sendMessage, regenerateReply };
}
