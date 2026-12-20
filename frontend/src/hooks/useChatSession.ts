import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  createConversation,
  deleteConversation,
  fetchConversation,
  fetchConversations,
  fetchModels,
  fetchPersonas,
  regenerateConversationMessage,
  streamConversationMessage,
  updateConversation,
  uploadAttachment,
} from "../lib/api";
import type {
  AttachmentItem,
  ChatMessage,
  ConversationSummary,
  FallbackNotice,
  ModelsCatalog,
  Persona,
} from "../types/chat";

export function useChatSession() {
  const [modelsCatalog, setModelsCatalog] = useState<ModelsCatalog | null>(null);
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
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

  const abortControllerRef = useRef<AbortController | null>(null);
  const searchQueryRef = useRef(searchQuery);
  searchQueryRef.current = searchQuery;

  const refreshConversations = useCallback(async (query?: string) => {
    try {
      const list = await fetchConversations(query ?? searchQueryRef.current);
      setConversations(list);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Impossible de charger l'historique.");
    }
  }, []);

  useEffect(() => {
    let active = true;
    Promise.all([fetchModels(), fetchPersonas(), fetchConversations()])
      .then(([catalog, personaList, convList]) => {
        if (!active) return;
        setModelsCatalog(catalog);
        setPersonas(personaList);
        setConversations(convList);
      })
      .catch((err) => {
        if (!active) return;
        setErrorMessage(
          err instanceof Error ? err.message : "Impossible de contacter le serveur."
        );
      });

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void refreshConversations(searchQuery);
    }, 180);
    return () => window.clearTimeout(timer);
  }, [searchQuery, refreshConversations]);

  const stopStreaming = useCallback(() => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setIsStreaming(false);
    setMessages((prev) => prev.map((m) => (m.isStreaming ? { ...m, isStreaming: false } : m)));
  }, []);

  const startNewChat = useCallback(() => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setIsStreaming(false);
    setActiveConversationId(null);
    setMessages([]);
    setPendingAttachments([]);
    setFallbackNotice(null);
    setErrorMessage(null);
  }, []);

  const selectConversation = useCallback(async (conversationId: string) => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setIsStreaming(false);
    setErrorMessage(null);
    setIsLoadingConversation(true);
    try {
      const detail = await fetchConversation(conversationId);
      setActiveConversationId(detail.id);
      setMessages(detail.messages);
      setSelectedModelId(detail.model_id);
      setSelectedPersonaId(detail.persona_id);
      setCustomSystemPrompt(detail.system_prompt ?? "");
      setPendingAttachments([]);

      const latestFallbackMsg = [...detail.messages]
        .reverse()
        .find((m) => m.role === "assistant" && m.fallback_from && m.model_used);
      setFallbackNotice(
        latestFallbackMsg?.fallback_from && latestFallbackMsg.model_used
          ? {
              modelUsed: latestFallbackMsg.model_used,
              fallbackFrom: latestFallbackMsg.fallback_from,
            }
          : null
      );
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Impossible d'ouvrir la conversation."
      );
    } finally {
      setIsLoadingConversation(false);
    }
  }, []);

  const renameConversation = useCallback(async (conversationId: string, title: string) => {
    const trimmed = title.trim();
    if (!trimmed) return;
    try {
      const updated = await updateConversation(conversationId, { title: trimmed });
      setConversations((prev) =>
        prev.map((c) => (c.id === conversationId ? { ...c, ...updated } : c))
      );
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Échec du renommage.");
    }
  }, []);

  const removeConversation = useCallback(
    async (conversationId: string) => {
      try {
        await deleteConversation(conversationId);
        setConversations((prev) => prev.filter((c) => c.id !== conversationId));
        if (activeConversationId === conversationId) {
          startNewChat();
        }
      } catch (err) {
        setErrorMessage(err instanceof Error ? err.message : "Échec de la suppression.");
      }
    },
    [activeConversationId, startNewChat]
  );

  const changeModel = useCallback(
    async (modelId: string) => {
      setSelectedModelId(modelId);
      if (activeConversationId) {
        try {
          const updated = await updateConversation(activeConversationId, { model_id: modelId });
          setConversations((prev) =>
            prev.map((c) => (c.id === activeConversationId ? { ...c, ...updated } : c))
          );
        } catch (err) {
          setErrorMessage(err instanceof Error ? err.message : "Échec du changement de modèle.");
        }
      }
    },
    [activeConversationId]
  );

  const changePersona = useCallback(
    async (personaId: string) => {
      setSelectedPersonaId(personaId);
      if (activeConversationId) {
        try {
          const updated = await updateConversation(activeConversationId, {
            persona_id: personaId,
          });
          setConversations((prev) =>
            prev.map((c) => (c.id === activeConversationId ? { ...c, ...updated } : c))
          );
        } catch (err) {
          setErrorMessage(err instanceof Error ? err.message : "Échec du changement de persona.");
        }
      }
    },
    [activeConversationId]
  );

  const saveCustomSystemPrompt = useCallback(
    async (prompt: string) => {
      setCustomSystemPrompt(prompt);
      if (activeConversationId) {
        try {
          const updated = await updateConversation(activeConversationId, {
            system_prompt: prompt.trim() || null,
          });
          setConversations((prev) =>
            prev.map((c) => (c.id === activeConversationId ? { ...c, ...updated } : c))
          );
        } catch (err) {
          setErrorMessage(
            err instanceof Error ? err.message : "Échec de l'enregistrement du prompt système."
          );
        }
      }
    },
    [activeConversationId]
  );

  const uploadFiles = useCallback(async (files: FileList | File[]) => {
    const fileList = Array.from(files);
    if (fileList.length === 0) return;

    setIsUploading(true);
    setErrorMessage(null);
    try {
      const uploaded: AttachmentItem[] = [];
      for (const file of fileList) {
        const item = await uploadAttachment(file);
        uploaded.push(item);
      }
      setPendingAttachments((prev) => [...prev, ...uploaded]);
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Échec du téléversement du fichier."
      );
    } finally {
      setIsUploading(false);
    }
  }, []);

  const removePendingAttachment = useCallback((attachmentId: string) => {
    setPendingAttachments((prev) => prev.filter((item) => item.id !== attachmentId));
  }, []);

  const sendMessage = useCallback(
    async (
      rawContent: string,
      options?: { replaceMessageId?: string; attachmentsOverride?: AttachmentItem[] }
    ) => {
      const content = rawContent.trim();
      if (!content || isStreaming) return;

      setErrorMessage(null);
      setFallbackNotice(null);

      const usedAttachments = options?.attachmentsOverride ?? pendingAttachments;
      if (!options?.attachmentsOverride) {
        setPendingAttachments([]);
      }

      let conversationId = activeConversationId;
      try {
        if (!conversationId) {
          const created = await createConversation({
            persona_id: selectedPersonaId,
            model_id: selectedModelId,
            system_prompt: customSystemPrompt.trim() || null,
          });
          conversationId = created.id;
          setActiveConversationId(created.id);
          setConversations((prev) => [created, ...prev]);
        }
      } catch (err) {
        setErrorMessage(
          err instanceof Error ? err.message : "Impossible de créer la conversation."
        );
        return;
      }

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
        const base = options?.replaceMessageId
          ? prev.slice(
              0,
              Math.max(
                0,
                prev.findIndex((m) => m.id === options.replaceMessageId)
              )
            )
          : prev;
        return [...base, optimisticUser, optimisticAssistant];
      });

      const controller = new AbortController();
      abortControllerRef.current = controller;
      setIsStreaming(true);

      let currentAssistantId = tempAssistantId;
      let currentUserId = tempUserId;

      try {
        await streamConversationMessage(
          conversationId,
          {
            content,
            attachment_ids: usedAttachments.map((a) => a.id),
            model_id: selectedModelId,
            persona_id: selectedPersonaId,
            system_prompt: customSystemPrompt.trim() || null,
            replace_message_id: options?.replaceMessageId ?? null,
          },
          {
            onMeta: (meta) => {
              const prevAssistantId = currentAssistantId;
              const prevUserId = currentUserId;
              currentAssistantId = meta.assistant_message_id;
              currentUserId = meta.user_message_id;

              if (meta.fallback_from) {
                setFallbackNotice({
                  modelUsed: meta.model_used,
                  fallbackFrom: meta.fallback_from,
                });
              }

              setMessages((prev) =>
                prev.map((m) => {
                  if (m.id === prevUserId) {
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
                })
              );
            },
            onToken: ({ text }) => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === currentAssistantId ? { ...m, content: m.content + text } : m
                )
              );
            },
            onTitle: ({ conversation_id, title }) => {
              setConversations((prev) =>
                prev.map((c) => (c.id === conversation_id ? { ...c, title } : c))
              );
            },
            onDone: (done) => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === currentAssistantId
                    ? {
                        ...m,
                        id: done.message_id || m.id,
                        model_used: done.model_used ?? m.model_used,
                        fallback_from: done.fallback_from ?? m.fallback_from,
                        isStreaming: false,
                      }
                    : m
                )
              );
            },
            onError: (errPayload) => {
              setErrorMessage(errPayload.message);
              setMessages((prev) =>
                prev
                  .map((m) => (m.id === currentAssistantId ? { ...m, isStreaming: false } : m))
                  .filter((m) => !(m.id === currentAssistantId && !m.content))
              );
            },
          },
          controller.signal
        );
        void refreshConversations();
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          setMessages((prev) =>
            prev
              .map((m) => (m.id === currentAssistantId ? { ...m, isStreaming: false } : m))
              .filter((m) => !(m.id === currentAssistantId && !m.content))
          );
          return;
        }
        const message =
          err instanceof ApiError && err.status === 429 && err.retryAfter
            ? `${err.message} (nouvel essai dans ${err.retryAfter} s)`
            : err instanceof Error
              ? err.message
              : "Erreur réseau pendant la génération.";
        setErrorMessage(message);
        setMessages((prev) =>
          prev
            .map((m) => (m.id === currentAssistantId ? { ...m, isStreaming: false } : m))
            .filter((m) => !(m.id === currentAssistantId && !m.content))
        );
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
        setIsStreaming(false);
      }
    },
    [
      activeConversationId,
      customSystemPrompt,
      isStreaming,
      pendingAttachments,
      refreshConversations,
      selectedModelId,
      selectedPersonaId,
    ]
  );

  const regenerateReply = useCallback(
    async (assistantMessageId: string) => {
      if (!activeConversationId || isStreaming) return;

      setErrorMessage(null);
      setFallbackNotice(null);

      const tempAssistantId = `temp-regen-${Date.now()}`;
      const nowIso = new Date().toISOString();

      setMessages((prev) => {
        const idx = prev.findIndex((m) => m.id === assistantMessageId);
        const kept = idx >= 0 ? prev.slice(0, idx) : prev;
        return [
          ...kept,
          {
            id: tempAssistantId,
            conversation_id: activeConversationId,
            role: "assistant",
            content: "",
            created_at: nowIso,
            attachments: [],
            isStreaming: true,
          },
        ];
      });

      const controller = new AbortController();
      abortControllerRef.current = controller;
      setIsStreaming(true);
      let currentAssistantId = tempAssistantId;

      try {
        await regenerateConversationMessage(
          activeConversationId,
          assistantMessageId,
          {
            model_id: selectedModelId,
            persona_id: selectedPersonaId,
            system_prompt: customSystemPrompt.trim() || null,
          },
          {
            onMeta: (meta) => {
              const prevId = currentAssistantId;
              currentAssistantId = meta.assistant_message_id;
              if (meta.fallback_from) {
                setFallbackNotice({
                  modelUsed: meta.model_used,
                  fallbackFrom: meta.fallback_from,
                });
              }
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === prevId
                    ? {
                        ...m,
                        id: meta.assistant_message_id,
                        model_used: meta.model_used,
                        fallback_from: meta.fallback_from,
                      }
                    : m
                )
              );
            },
            onToken: ({ text }) => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === currentAssistantId ? { ...m, content: m.content + text } : m
                )
              );
            },
            onDone: (done) => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === currentAssistantId
                    ? {
                        ...m,
                        id: done.message_id || m.id,
                        model_used: done.model_used ?? m.model_used,
                        fallback_from: done.fallback_from ?? m.fallback_from,
                        isStreaming: false,
                      }
                    : m
                )
              );
            },
            onError: (errPayload) => {
              setErrorMessage(errPayload.message);
              setMessages((prev) =>
                prev
                  .map((m) => (m.id === currentAssistantId ? { ...m, isStreaming: false } : m))
                  .filter((m) => !(m.id === currentAssistantId && !m.content))
              );
            },
          },
          controller.signal
        );
        void refreshConversations();
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          setMessages((prev) =>
            prev
              .map((m) => (m.id === currentAssistantId ? { ...m, isStreaming: false } : m))
              .filter((m) => !(m.id === currentAssistantId && !m.content))
          );
          return;
        }
        setErrorMessage(
          err instanceof Error ? err.message : "Erreur pendant la régénération."
        );
        setMessages((prev) =>
          prev
            .map((m) => (m.id === currentAssistantId ? { ...m, isStreaming: false } : m))
            .filter((m) => !(m.id === currentAssistantId && !m.content))
        );
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
        setIsStreaming(false);
      }
    },
    [
      activeConversationId,
      customSystemPrompt,
      isStreaming,
      refreshConversations,
      selectedModelId,
      selectedPersonaId,
    ]
  );

  return {
    modelsCatalog,
    personas,
    conversations,
    searchQuery,
    setSearchQuery,
    activeConversationId,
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
    dismissError: () => setErrorMessage(null),
    startNewChat,
    selectConversation,
    renameConversation,
    removeConversation,
    changeModel,
    changePersona,
    saveCustomSystemPrompt,
    uploadFiles,
    removePendingAttachment,
    sendMessage,
    regenerateReply,
    stopStreaming,
  };
}
