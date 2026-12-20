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

function formatApiError(err: unknown, fallback: string): string {
  if (err instanceof ApiError && err.status === 429 && err.retryAfter) {
    return `${err.message} (nouvel essai dans ${err.retryAfter} s)`;
  }
  return err instanceof Error ? err.message : fallback;
}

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
  const isStreamingRef = useRef(false);
  const loadAbortControllerRef = useRef<AbortController | null>(null);
  const loadSeqRef = useRef(0);
  const streamSeqRef = useRef(0);
  const listSeqRef = useRef(0);
  const messagesRef = useRef(messages);
  messagesRef.current = messages;
  const fallbackNoticeRef = useRef(fallbackNotice);
  fallbackNoticeRef.current = fallbackNotice;
  const searchQueryRef = useRef(searchQuery);
  searchQueryRef.current = searchQuery;

  const refreshConversations = useCallback(async (query?: string) => {
    const requestSeq = ++listSeqRef.current;
    try {
      const list = await fetchConversations(query ?? searchQueryRef.current);
      if (listSeqRef.current !== requestSeq) return;
      setConversations(list);
    } catch (err) {
      if (listSeqRef.current !== requestSeq) return;
      setErrorMessage(err instanceof Error ? err.message : "Impossible de charger l'historique.");
    }
  }, []);

  useEffect(() => {
    let active = true;
    const initialListSeq = ++listSeqRef.current;
    Promise.all([fetchModels(), fetchPersonas(), fetchConversations()])
      .then(([catalog, personaList, convList]) => {
        if (!active) return;
        setModelsCatalog(catalog);
        setPersonas(personaList);
        if (listSeqRef.current === initialListSeq) {
          setConversations(convList);
        }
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
    isStreamingRef.current = false;
    setIsStreaming(false);
    setMessages((prev) =>
      prev
        .map((m) => (m.isStreaming ? { ...m, isStreaming: false } : m))
        .filter((m) => !(m.role === "assistant" && !m.content))
    );
  }, []);

  const startNewChat = useCallback(() => {
    loadSeqRef.current += 1;
    streamSeqRef.current += 1;
    loadAbortControllerRef.current?.abort();
    loadAbortControllerRef.current = null;
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    isStreamingRef.current = false;
    setIsLoadingConversation(false);
    setIsStreaming(false);
    setActiveConversationId(null);
    setMessages([]);
    setPendingAttachments([]);
    setFallbackNotice(null);
    setErrorMessage(null);
  }, []);

  const selectConversation = useCallback(async (conversationId: string) => {
    const requestSeq = ++loadSeqRef.current;
    streamSeqRef.current += 1;
    loadAbortControllerRef.current?.abort();
    const loadController = new AbortController();
    loadAbortControllerRef.current = loadController;

    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    isStreamingRef.current = false;
    setIsStreaming(false);
    setErrorMessage(null);
    setIsLoadingConversation(true);
    try {
      const detail = await fetchConversation(conversationId, loadController.signal);
      if (loadSeqRef.current !== requestSeq) {
        return;
      }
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
      if (
        loadSeqRef.current !== requestSeq ||
        (err instanceof DOMException && err.name === "AbortError")
      ) {
        return;
      }
      setErrorMessage(
        err instanceof Error ? err.message : "Impossible d'ouvrir la conversation."
      );
    } finally {
      if (loadSeqRef.current === requestSeq) {
        loadAbortControllerRef.current = null;
        setIsLoadingConversation(false);
      }
    }
  }, []);

  const renameConversation = useCallback(async (conversationId: string, title: string) => {
    const trimmed = title.trim();
    if (!trimmed) return;
    try {
      const updated = await updateConversation(conversationId, { title: trimmed });
      listSeqRef.current += 1;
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
        listSeqRef.current += 1;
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
          listSeqRef.current += 1;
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
          listSeqRef.current += 1;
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
          listSeqRef.current += 1;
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
      setErrorMessage(formatApiError(err, "Échec du téléversement du fichier."));
    } finally {
      setIsUploading(false);
    }
  }, []);

  const removePendingAttachment = useCallback((attachmentId: string) => {
    setPendingAttachments((prev) => prev.filter((item) => item.id !== attachmentId));
  }, []);

  const reconcileConversationMessages = useCallback(
    async (targetConversationId: string, expectedLoadSeq: number, expectedStreamSeq: number) => {
      try {
        const detail = await fetchConversation(targetConversationId);
        if (
          loadSeqRef.current !== expectedLoadSeq ||
          streamSeqRef.current !== expectedStreamSeq
        ) {
          return;
        }
        setMessages(detail.messages);
      } catch {
        return;
      }
    },
    []
  );

  const sendMessage = useCallback(
    async (
      rawContent: string,
      options?: { replaceMessageId?: string; attachmentsOverride?: AttachmentItem[] }
    ) => {
      const content = rawContent.trim();
      if (!content || isStreamingRef.current) return;

      const controller = new AbortController();
      abortControllerRef.current = controller;
      isStreamingRef.current = true;
      const myStreamSeq = ++streamSeqRef.current;
      const isCurrentStream = () => streamSeqRef.current === myStreamSeq;
      setIsStreaming(true);
      setErrorMessage(null);

      const usedAttachments = options?.attachmentsOverride ?? pendingAttachments;
      const restorePendingAttachments = () => {
        if (!options?.attachmentsOverride && usedAttachments.length > 0) {
          setPendingAttachments((prev) => [...usedAttachments, ...prev]);
        }
      };

      const sessionLoadSeq = loadSeqRef.current;
      let conversationId = activeConversationId;
      let currentAssistantId = "";
      let currentUserId = "";
      let responseOpened = false;
      let hasStreamStarted = false;
      let receivedTerminalEvent = false;
      let previousMessages = messagesRef.current;
      let previousFallbackNotice = fallbackNoticeRef.current;
      let appliedOptimisticMessages = false;

      try {
        if (!conversationId) {
          const created = await createConversation(
            {
              persona_id: selectedPersonaId,
              model_id: selectedModelId,
              system_prompt: customSystemPrompt.trim() || null,
            },
            controller.signal
          );
          if (loadSeqRef.current !== sessionLoadSeq || !isCurrentStream()) {
            return;
          }
          conversationId = created.id;
          setActiveConversationId(created.id);
          listSeqRef.current += 1;
          setConversations((prev) => [created, ...prev]);
        }

        previousMessages = messagesRef.current;
        previousFallbackNotice = fallbackNoticeRef.current;

        if (!options?.attachmentsOverride) {
          setPendingAttachments([]);
        }
        setFallbackNotice(null);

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
          if (!options?.replaceMessageId) {
            return [...prev, optimisticUser, optimisticAssistant];
          }
          const idx = prev.findIndex((m) => m.id === options.replaceMessageId);
          const base = idx >= 0 ? prev.slice(0, idx) : prev;
          return [...base, optimisticUser, optimisticAssistant];
        });
        appliedOptimisticMessages = true;

        currentAssistantId = tempAssistantId;
        currentUserId = tempUserId;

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
            onOpen: () => {
              responseOpened = true;
            },
            onMeta: (meta) => {
              if (!isCurrentStream()) return;
              hasStreamStarted = true;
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
              if (!isCurrentStream()) return;
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === currentAssistantId ? { ...m, content: m.content + text } : m
                )
              );
            },
            onTitle: ({ conversation_id, title }) => {
              listSeqRef.current += 1;
              setConversations((prev) =>
                prev.map((c) => (c.id === conversation_id ? { ...c, title } : c))
              );
            },
            onDone: (done) => {
              if (!isCurrentStream()) return;
              receivedTerminalEvent = true;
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
              if (!isCurrentStream()) return;
              receivedTerminalEvent = true;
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
        if (!isCurrentStream()) {
          return;
        }
        if (!responseOpened) {
          setMessages(previousMessages);
          setFallbackNotice(previousFallbackNotice);
          restorePendingAttachments();
          if (!receivedTerminalEvent) {
            setErrorMessage("Le flux de réponse s'est terminé prématurément.");
          }
        } else if (!hasStreamStarted) {
          setMessages((prev) =>
            prev
              .map((m) => (m.id === currentAssistantId ? { ...m, isStreaming: false } : m))
              .filter((m) => !(m.id === currentAssistantId && !m.content))
          );
          if (!receivedTerminalEvent) {
            setErrorMessage("Le flux de réponse s'est terminé prématurément.");
          }
          await reconcileConversationMessages(conversationId, sessionLoadSeq, myStreamSeq);
        } else if (!receivedTerminalEvent) {
          setMessages((prev) =>
            prev
              .map((m) => (m.id === currentAssistantId ? { ...m, isStreaming: false } : m))
              .filter((m) => !(m.id === currentAssistantId && !m.content))
          );
        }
        void refreshConversations();
      } catch (err) {
        if (!isCurrentStream()) {
          return;
        }
        const isAbort = err instanceof DOMException && err.name === "AbortError";
        if (!appliedOptimisticMessages) {
          if (!isAbort) {
            setErrorMessage(formatApiError(err, "Impossible de créer la conversation."));
          }
          return;
        }
        if (!responseOpened) {
          setMessages(previousMessages);
          setFallbackNotice(previousFallbackNotice);
          restorePendingAttachments();
          if (!isAbort) {
            setErrorMessage(formatApiError(err, "Erreur réseau pendant la génération."));
          }
          return;
        }
        if (!isAbort) {
          setErrorMessage(formatApiError(err, "Erreur réseau pendant la génération."));
        }
        setMessages((prev) =>
          prev
            .map((m) => (m.id === currentAssistantId ? { ...m, isStreaming: false } : m))
            .filter((m) => !(m.id === currentAssistantId && !m.content))
        );
        if (!hasStreamStarted && conversationId) {
          await reconcileConversationMessages(conversationId, sessionLoadSeq, myStreamSeq);
        }
        void refreshConversations();
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
          isStreamingRef.current = false;
          setIsStreaming(false);
        }
      }
    },
    [
      activeConversationId,
      customSystemPrompt,
      pendingAttachments,
      reconcileConversationMessages,
      refreshConversations,
      selectedModelId,
      selectedPersonaId,
    ]
  );

  const regenerateReply = useCallback(
    async (assistantMessageId: string) => {
      if (!activeConversationId || isStreamingRef.current) return;

      const controller = new AbortController();
      abortControllerRef.current = controller;
      isStreamingRef.current = true;
      const myStreamSeq = ++streamSeqRef.current;
      const isCurrentStream = () => streamSeqRef.current === myStreamSeq;
      setIsStreaming(true);

      setErrorMessage(null);
      const sessionLoadSeq = loadSeqRef.current;
      const previousMessages = messagesRef.current;
      const previousFallbackNotice = fallbackNoticeRef.current;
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

      let currentAssistantId = tempAssistantId;
      let responseOpened = false;
      let hasStreamStarted = false;
      let receivedTerminalEvent = false;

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
            onOpen: () => {
              responseOpened = true;
            },
            onMeta: (meta) => {
              if (!isCurrentStream()) return;
              hasStreamStarted = true;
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
              if (!isCurrentStream()) return;
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === currentAssistantId ? { ...m, content: m.content + text } : m
                )
              );
            },
            onDone: (done) => {
              if (!isCurrentStream()) return;
              receivedTerminalEvent = true;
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
              if (!isCurrentStream()) return;
              receivedTerminalEvent = true;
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
        if (!isCurrentStream()) {
          return;
        }
        if (!responseOpened) {
          setMessages(previousMessages);
          setFallbackNotice(previousFallbackNotice);
          if (!receivedTerminalEvent) {
            setErrorMessage("Le flux de régénération s'est terminé prématurément.");
          }
        } else if (!hasStreamStarted) {
          setMessages((prev) =>
            prev
              .map((m) => (m.id === currentAssistantId ? { ...m, isStreaming: false } : m))
              .filter((m) => !(m.id === currentAssistantId && !m.content))
          );
          if (!receivedTerminalEvent) {
            setErrorMessage("Le flux de régénération s'est terminé prématurément.");
          }
          await reconcileConversationMessages(activeConversationId, sessionLoadSeq, myStreamSeq);
        } else if (!receivedTerminalEvent) {
          setMessages((prev) =>
            prev
              .map((m) => (m.id === currentAssistantId ? { ...m, isStreaming: false } : m))
              .filter((m) => !(m.id === currentAssistantId && !m.content))
          );
        }
        void refreshConversations();
      } catch (err) {
        if (!isCurrentStream()) {
          return;
        }
        const isAbort = err instanceof DOMException && err.name === "AbortError";
        if (!responseOpened) {
          setMessages(previousMessages);
          setFallbackNotice(previousFallbackNotice);
          if (!isAbort) {
            setErrorMessage(formatApiError(err, "Erreur pendant la régénération."));
          }
          return;
        }
        if (!isAbort) {
          setErrorMessage(formatApiError(err, "Erreur pendant la régénération."));
        }
        setMessages((prev) =>
          prev
            .map((m) => (m.id === currentAssistantId ? { ...m, isStreaming: false } : m))
            .filter((m) => !(m.id === currentAssistantId && !m.content))
        );
        if (!hasStreamStarted) {
          await reconcileConversationMessages(activeConversationId, sessionLoadSeq, myStreamSeq);
        }
        void refreshConversations();
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
          isStreamingRef.current = false;
          setIsStreaming(false);
        }
      }
    },
    [
      activeConversationId,
      customSystemPrompt,
      reconcileConversationMessages,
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
