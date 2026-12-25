import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  AttachmentItem,
  ChatMessage,
  ConversationSummary,
  FallbackNotice,
  ModelsCatalog,
  Persona,
} from "../types/chat";
import { useBackendWakeup } from "./useBackendWakeup";
import { useChatStreaming } from "./useChatStreaming";
import {
  useConversationActions,
  type SessionStateRefs,
  type SessionStateSetters,
} from "./useConversationActions";

function useSessionRefs(
  activeConversationId: string | null,
  searchQuery: string,
  messages: ChatMessage[],
  fallbackNotice: FallbackNotice | null
) {
  const abortControllerRef = useRef<AbortController | null>(null);
  const isStreamingRef = useRef(false);
  const loadAbortControllerRef = useRef<AbortController | null>(null);
  const loadSeqRef = useRef(0);
  const streamSeqRef = useRef(0);
  const listSeqRef = useRef(0);
  const activeConversationIdRef = useRef(activeConversationId);
  activeConversationIdRef.current = activeConversationId;
  const searchQueryRef = useRef(searchQuery);
  searchQueryRef.current = searchQuery;
  const isWakingBackendRef = useRef(false);
  const messagesRef = useRef(messages);
  messagesRef.current = messages;
  const fallbackNoticeRef = useRef(fallbackNotice);
  fallbackNoticeRef.current = fallbackNotice;

  const refs = useMemo<SessionStateRefs>(
    () => ({
      abortControllerRef,
      isStreamingRef,
      loadAbortControllerRef,
      loadSeqRef,
      streamSeqRef,
      listSeqRef,
      activeConversationIdRef,
      searchQueryRef,
      isWakingBackendRef,
    }),
    []
  );

  return { refs, messagesRef, fallbackNoticeRef };
}

function useSessionCoreState() {
  const [modelsCatalog, setModelsCatalog] = useState<ModelsCatalog | null>(null);
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [activeConversationTitle, setActiveConversationTitle] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [selectedModelId, setSelectedModelId] = useState("auto");
  const [selectedPersonaId, setSelectedPersonaId] = useState("general");
  const [customSystemPrompt, setCustomSystemPrompt] = useState("");
  const [pendingAttachments, setPendingAttachments] = useState<AttachmentItem[]>([]);
  const [isUploading, setIsUploading] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isLoadingConversation, setIsLoadingConversation] = useState(false);
  const [fallbackNotice, setFallbackNotice] = useState<FallbackNotice | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const { refs, messagesRef, fallbackNoticeRef } = useSessionRefs(
    activeConversationId,
    searchQuery,
    messages,
    fallbackNotice
  );

  const setters = useMemo<SessionStateSetters>(
    () => ({
      setConversations,
      setActiveConversationId,
      setActiveConversationTitle,
      setMessages,
      setSelectedModelId,
      setSelectedPersonaId,
      setCustomSystemPrompt,
      setPendingAttachments,
      setIsUploading,
      setIsStreaming,
      setIsLoadingConversation,
      setFallbackNotice,
      setErrorMessage,
    }),
    []
  );

  return {
    state: {
      modelsCatalog,
      personas,
      conversations,
      searchQuery,
      activeConversationId,
      activeConversationTitle,
      messages,
      selectedModelId,
      selectedPersonaId,
      customSystemPrompt,
      pendingAttachments,
      isUploading,
      isStreaming,
      isLoadingConversation,
      fallbackNotice,
      errorMessage,
    },
    setModelsCatalog,
    setPersonas,
    setSearchQuery,
    refs,
    setters,
    messagesRef,
    fallbackNoticeRef,
  };
}

export interface UseChatSessionOptions {
  useRag?: boolean;
}

export function useChatSession(options: UseChatSessionOptions = {}) {
  const defaultUseRag = options.useRag ?? true;
  const core = useSessionCoreState();
  const isFirstSearchEffectRef = useRef(true);

  const actions = useConversationActions(core.state.activeConversationId, core.refs, core.setters);
  const { refreshConversations, reconcileConversationMessages } = actions;
  const wakeup = useBackendWakeup({
    setModelsCatalog: core.setModelsCatalog,
    setPersonas: core.setPersonas,
    setConversations: core.setters.setConversations,
    setErrorMessage: core.setters.setErrorMessage,
    searchQueryRef: core.refs.searchQueryRef,
    listSeqRef: core.refs.listSeqRef,
    isWakingBackendRef: core.refs.isWakingBackendRef,
    refreshConversations,
  });

  useEffect(() => {
    if (isFirstSearchEffectRef.current) {
      isFirstSearchEffectRef.current = false;
      return;
    }
    if (core.refs.isWakingBackendRef.current) return;
    const timer = window.setTimeout(() => {
      if (!core.refs.isWakingBackendRef.current) {
        void refreshConversations(core.state.searchQuery);
      }
    }, 180);
    return () => window.clearTimeout(timer);
  }, [core.state.searchQuery, refreshConversations, core.refs]);

  const streamingParams = useMemo(
    () => ({
      activeConversationId: core.state.activeConversationId,
      selectedModelId: core.state.selectedModelId,
      selectedPersonaId: core.state.selectedPersonaId,
      customSystemPrompt: core.state.customSystemPrompt,
      useRag: defaultUseRag,
      pendingAttachments: core.state.pendingAttachments,
      messagesRef: core.messagesRef,
      fallbackNoticeRef: core.fallbackNoticeRef,
      refs: core.refs,
      setters: core.setters,
      reconcileConversationMessages,
      refreshConversations,
    }),
    [
      core.state.activeConversationId,
      core.state.selectedModelId,
      core.state.selectedPersonaId,
      core.state.customSystemPrompt,
      defaultUseRag,
      core.state.pendingAttachments,
      core.messagesRef,
      core.fallbackNoticeRef,
      core.refs,
      core.setters,
      reconcileConversationMessages,
      refreshConversations,
    ]
  );

  const streaming = useChatStreaming(streamingParams);
  const dismissError = useCallback(() => core.setters.setErrorMessage(null), [core.setters]);

  return {
    ...core.state,
    setSearchQuery: core.setSearchQuery,
    ...wakeup,
    dismissError,
    startNewChat: actions.startNewChat,
    selectConversation: actions.selectConversation,
    renameConversation: actions.renameConversation,
    removeConversation: actions.removeConversation,
    changeModel: actions.changeModel,
    changePersona: actions.changePersona,
    saveCustomSystemPrompt: actions.saveCustomSystemPrompt,
    uploadFiles: actions.uploadFiles,
    removePendingAttachment: actions.removePendingAttachment,
    ...streaming,
  };
}
