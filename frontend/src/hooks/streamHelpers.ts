import type { Dispatch, MutableRefObject, SetStateAction } from "react";
import { ApiError } from "../lib/api";
import type { SseHandlers } from "../lib/sse";
import type {
  ChatMessage,
  ConversationSummary,
  FallbackNotice,
  GraphPathItem,
  RetrievedSource,
  StreamDonePayload,
  StreamMetaPayload,
  VisualPageItem,
} from "../types/chat";

export function formatApiError(err: unknown, fallback: string): string {
  if (err instanceof ApiError && err.status === 429 && err.retryAfter) {
    return `${err.message} (nouvel essai dans ${err.retryAfter} s)`;
  }
  return err instanceof Error ? err.message : fallback;
}

export function finalizeAssistantMessage(
  messages: ChatMessage[],
  assistantId: string
): ChatMessage[] {
  return messages
    .map((m) => (m.id === assistantId ? { ...m, isStreaming: false } : m))
    .filter((m) => !(m.id === assistantId && !m.content));
}

function applyMetaToMessages(
  prev: ChatMessage[],
  prevAssistantId: string,
  prevUserId: string | null,
  meta: StreamMetaPayload
): ChatMessage[] {
  return prev.map((m) => {
    if (prevUserId !== null && m.id === prevUserId) {
      return { ...m, id: meta.user_message_id };
    }
    if (m.id === prevAssistantId) {
      return {
        ...m,
        id: meta.assistant_message_id,
        model_used: meta.model_used,
        fallback_from: meta.fallback_from,
      };
    }
    return m;
  });
}

function applySourcesToMessages(
  prev: ChatMessage[],
  assistantId: string,
  sources: RetrievedSource[],
  graphPaths?: GraphPathItem[],
  visualPages?: VisualPageItem[]
): ChatMessage[] {
  return prev.map((m) =>
    m.id === assistantId
      ? {
          ...m,
          sources,
          ...(graphPaths && graphPaths.length > 0 ? { graph_paths: graphPaths } : {}),
          ...(visualPages && visualPages.length > 0 ? { visual_pages: visualPages } : {}),
        }
      : m
  );
}

function applyTokenToMessages(
  prev: ChatMessage[],
  assistantId: string,
  text: string,
  measuredTtft: number | undefined
): ChatMessage[] {
  return prev.map((m) =>
    m.id === assistantId
      ? {
          ...m,
          content: m.content + text,
          ...(measuredTtft !== undefined ? { ttft_ms: measuredTtft } : {}),
        }
      : m
  );
}

function applyDoneToMessages(
  prev: ChatMessage[],
  assistantId: string,
  done: StreamDonePayload
): ChatMessage[] {
  return prev.map((m) =>
    m.id === assistantId
      ? {
          ...m,
          id: done.message_id || m.id,
          model_used: done.model_used ?? m.model_used,
          fallback_from: done.fallback_from ?? m.fallback_from,
          isStreaming: false,
        }
      : m
  );
}

interface StreamRuntimeState {
  currentAssistantId: string;
  currentUserId: string | null;
  responseOpened: boolean;
  hasStreamStarted: boolean;
  receivedTerminalEvent: boolean;
  firstTokenRecorded: boolean;
  streamStartedAt: number;
}

export interface ManagedStreamConfig {
  conversationId: string;
  tempAssistantId: string;
  tempUserId?: string;
  includeTitleHandler?: boolean;
  sessionLoadSeq: number;
  myStreamSeq: number;
  previousMessages: ChatMessage[];
  previousFallbackNotice: FallbackNotice | null;
  prematureEofMessage: string;
  networkErrorMessage: string;
  isCurrentStream: () => boolean;
  onRollbackBeforeOpen?: () => void;
  setMessages: Dispatch<SetStateAction<ChatMessage[]>>;
  setFallbackNotice: Dispatch<SetStateAction<FallbackNotice | null>>;
  setErrorMessage: Dispatch<SetStateAction<string | null>>;
  setConversations: Dispatch<SetStateAction<ConversationSummary[]>>;
  setActiveConversationTitle: Dispatch<SetStateAction<string | null>>;
  activeConversationIdRef: MutableRefObject<string | null>;
  listSeqRef: MutableRefObject<number>;
  reconcileConversationMessages: (
    targetConversationId: string,
    expectedLoadSeq: number,
    expectedStreamSeq: number
  ) => Promise<void>;
  refreshConversations: (query?: string) => Promise<void>;
  execute: (handlers: SseHandlers) => Promise<void>;
}

function buildStreamHandlers(
  state: StreamRuntimeState,
  config: ManagedStreamConfig
): SseHandlers {
  const handlers: SseHandlers = {
    onOpen: () => {
      state.responseOpened = true;
    },
    onMeta: (meta) => {
      if (!config.isCurrentStream()) return;
      state.hasStreamStarted = true;
      const prevAssistantId = state.currentAssistantId;
      const prevUserId = state.currentUserId;
      state.currentAssistantId = meta.assistant_message_id;
      if (state.currentUserId !== null) {
        state.currentUserId = meta.user_message_id;
      }
      if (meta.fallback_from) {
        config.setFallbackNotice({
          modelUsed: meta.model_used,
          fallbackFrom: meta.fallback_from,
        });
      }
      config.setMessages((prev) =>
        applyMetaToMessages(prev, prevAssistantId, prevUserId, meta)
      );
    },
    onSources: ({ sources, graph_paths, visual_pages }) => {
      if (!config.isCurrentStream()) return;
      config.setMessages((prev) =>
        applySourcesToMessages(prev, state.currentAssistantId, sources, graph_paths, visual_pages)
      );
    },
    onToken: ({ text }) => {
      if (!config.isCurrentStream()) return;
      let measuredTtft: number | undefined;
      if (!state.firstTokenRecorded && text.length > 0) {
        state.firstTokenRecorded = true;
        measuredTtft = Math.max(0, Math.round(performance.now() - state.streamStartedAt));
      }
      config.setMessages((prev) =>
        applyTokenToMessages(prev, state.currentAssistantId, text, measuredTtft)
      );
    },
    onDone: (done) => {
      if (!config.isCurrentStream()) return;
      state.receivedTerminalEvent = true;
      config.setMessages((prev) =>
        applyDoneToMessages(prev, state.currentAssistantId, done)
      );
    },
    onError: (errPayload) => {
      if (!config.isCurrentStream()) return;
      state.receivedTerminalEvent = true;
      config.setErrorMessage(errPayload.message);
      config.setMessages((prev) => finalizeAssistantMessage(prev, state.currentAssistantId));
    },
  };

  if (config.includeTitleHandler) {
    handlers.onTitle = ({ conversation_id, title }) => {
      config.listSeqRef.current += 1;
      config.setConversations((prev) =>
        prev.map((c) => (c.id === conversation_id ? { ...c, title } : c))
      );
      if (config.activeConversationIdRef.current === conversation_id) {
        config.setActiveConversationTitle(title);
      }
    };
  }

  return handlers;
}

async function handleStreamCompletion(
  state: StreamRuntimeState,
  config: ManagedStreamConfig
): Promise<void> {
  if (!state.responseOpened) {
    config.setMessages(config.previousMessages);
    config.setFallbackNotice(config.previousFallbackNotice);
    config.onRollbackBeforeOpen?.();
    if (!state.receivedTerminalEvent) {
      config.setErrorMessage(config.prematureEofMessage);
    }
  } else if (!state.hasStreamStarted) {
    config.setMessages((prev) => finalizeAssistantMessage(prev, state.currentAssistantId));
    if (!state.receivedTerminalEvent) {
      config.setErrorMessage(config.prematureEofMessage);
    }
    await config.reconcileConversationMessages(
      config.conversationId,
      config.sessionLoadSeq,
      config.myStreamSeq
    );
  } else if (!state.receivedTerminalEvent) {
    config.setMessages((prev) => finalizeAssistantMessage(prev, state.currentAssistantId));
  }
  void config.refreshConversations();
}

async function handleStreamError(
  err: unknown,
  state: StreamRuntimeState,
  config: ManagedStreamConfig
): Promise<void> {
  const isAbort = err instanceof DOMException && err.name === "AbortError";
  if (!state.responseOpened) {
    config.setMessages(config.previousMessages);
    config.setFallbackNotice(config.previousFallbackNotice);
    config.onRollbackBeforeOpen?.();
    if (!isAbort) {
      config.setErrorMessage(formatApiError(err, config.networkErrorMessage));
    }
    return;
  }

  if (!isAbort) {
    config.setErrorMessage(formatApiError(err, config.networkErrorMessage));
  }
  config.setMessages((prev) => finalizeAssistantMessage(prev, state.currentAssistantId));
  if (!state.hasStreamStarted) {
    await config.reconcileConversationMessages(
      config.conversationId,
      config.sessionLoadSeq,
      config.myStreamSeq
    );
  }
  void config.refreshConversations();
}

export async function runManagedStream(config: ManagedStreamConfig): Promise<void> {
  const state: StreamRuntimeState = {
    currentAssistantId: config.tempAssistantId,
    currentUserId: config.tempUserId ?? null,
    responseOpened: false,
    hasStreamStarted: false,
    receivedTerminalEvent: false,
    firstTokenRecorded: false,
    streamStartedAt: performance.now(),
  };

  try {
    await config.execute(buildStreamHandlers(state, config));
    if (!config.isCurrentStream()) return;
    await handleStreamCompletion(state, config);
  } catch (err) {
    if (!config.isCurrentStream()) return;
    await handleStreamError(err, state, config);
  }
}
