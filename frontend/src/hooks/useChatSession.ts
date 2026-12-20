import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  createConversation,
  deleteConversation,
  fetchConversation,
  fetchConversations,
  fetchHealth,
  fetchModels,
  fetchPersonas,
  isTransientWakeupError,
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

const WAKE_SLOW_THRESHOLD_MS = 1500;
const WAKE_RETRY_DELAYS_MS = [1500, 2500, 4000, 6000, 8000, 8000];

function waitWithSignal(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const timer = window.setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

export function useChatSession() {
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
  const [isWakingBackend, setIsWakingBackend] = useState(false);
  const [wakeAttempt, setWakeAttempt] = useState(0);
  const [wakeFailed, setWakeFailed] = useState(false);
  const [bootGeneration, setBootGeneration] = useState(0);
  const [fallbackNotice, setFallbackNotice] = useState<FallbackNotice | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);
  const isStreamingRef = useRef(false);
  const loadAbortControllerRef = useRef<AbortController | null>(null);
  const isFirstSearchEffectRef = useRef(true);
  const loadSeqRef = useRef(0);
  const streamSeqRef = useRef(0);
  const listSeqRef = useRef(0);
  const activeConversationIdRef = useRef(activeConversationId);
  activeConversationIdRef.current = activeConversationId;
  const messagesRef = useRef(messages);
  messagesRef.current = messages;
  const fallbackNoticeRef = useRef(fallbackNotice);
  fallbackNoticeRef.current = fallbackNotice;
  const searchQueryRef = useRef(searchQuery);
  searchQueryRef.current = searchQuery;
  const isWakingBackendRef = useRef(isWakingBackend);
  isWakingBackendRef.current = isWakingBackend;

  const refreshConversations = useCallback(async (query?: string) => {
    const requestSeq = ++listSeqRef.current;
    try {
      const list = await fetchConversations(query ?? searchQueryRef.current);
      if (listSeqRef.current !== requestSeq) return;
      setConversations(list);
    } catch (err) {
      if (listSeqRef.current !== requestSeq) return;
      if (isWakingBackendRef.current && isTransientWakeupError(err)) return;
      setErrorMessage(err instanceof Error ? err.message : "Impossible de charger l'historique.");
    }
  }, []);

  const retryBackendBoot = useCallback(() => {
    setWakeFailed(false);
    setErrorMessage(null);
    setBootGeneration((gen) => gen + 1);
  }, []);

  useEffect(() => {
    let active = true;
    const bootController = new AbortController();
    const setWakingBackend = (waking: boolean) => {
      isWakingBackendRef.current = waking;
      setIsWakingBackend(waking);
    };
    let slowTimer: number | null = window.setTimeout(() => {
      if (active) {
        setWakingBackend(true);
      }
    }, WAKE_SLOW_THRESHOLD_MS);

    const clearSlowTimer = () => {
      if (slowTimer !== null) {
        window.clearTimeout(slowTimer);
        slowTimer = null;
      }
    };

    const runBoot = async () => {
      setWakeFailed(false);
      setWakeAttempt(0);

      for (let attempt = 0; attempt <= WAKE_RETRY_DELAYS_MS.length; attempt += 1) {
        if (!active || bootController.signal.aborted) return;

        if (attempt > 0) {
          setWakingBackend(true);
          setWakeAttempt(attempt);
          try {
            await waitWithSignal(WAKE_RETRY_DELAYS_MS[attempt - 1], bootController.signal);
          } catch {
            return;
          }
        }

        if (!active || bootController.signal.aborted) return;

        try {
          if (attempt > 0) {
            await fetchHealth(bootController.signal);
          }

          if (!active || bootController.signal.aborted) return;
          const bootSearchQuery = searchQueryRef.current;
          const initialListSeq = ++listSeqRef.current;

          const [catalog, personaList, convList] = await Promise.all([
            fetchModels(bootController.signal),
            fetchPersonas(bootController.signal),
            fetchConversations(bootSearchQuery, bootController.signal),
          ]);

          if (!active) return;
          clearSlowTimer();
          setModelsCatalog(catalog);
          setPersonas(personaList);
          setWakingBackend(false);
          setWakeAttempt(0);
          setWakeFailed(false);
          setErrorMessage(null);
          if (searchQueryRef.current !== bootSearchQuery) {
            void refreshConversations(searchQueryRef.current);
          } else if (listSeqRef.current === initialListSeq) {
            setConversations(convList);
          }
          return;
        } catch (err) {
          if (!active || (err instanceof DOMException && err.name === "AbortError")) {
            return;
          }

          if (isTransientWakeupError(err)) {
            clearSlowTimer();
            if (attempt < WAKE_RETRY_DELAYS_MS.length) {
              setWakingBackend(true);
              continue;
            }
            setWakingBackend(false);
            setWakeFailed(true);
            return;
          }

          clearSlowTimer();
          setWakingBackend(false);
          setErrorMessage(
            err instanceof Error ? err.message : "Impossible de contacter le serveur."
          );
          return;
        }
      }
    };

    void runBoot();

    return () => {
      active = false;
      clearSlowTimer();
      bootController.abort();
    };
  }, [bootGeneration, refreshConversations]);

  useEffect(() => {
    if (isFirstSearchEffectRef.current) {
      isFirstSearchEffectRef.current = false;
      return;
    }
    if (isWakingBackendRef.current) {
      return;
    }
    const timer = window.setTimeout(() => {
      if (isWakingBackendRef.current) return;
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
    activeConversationIdRef.current = null;
    setActiveConversationId(null);
    setActiveConversationTitle(null);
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
      activeConversationIdRef.current = detail.id;
      setActiveConversationId(detail.id);
      setActiveConversationTitle(detail.title);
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
      if (activeConversationIdRef.current === conversationId) {
        setActiveConversationTitle(updated.title);
      }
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
        if (activeConversationIdRef.current === detail.id) {
          setActiveConversationTitle(detail.title);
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
          activeConversationIdRef.current = created.id;
          setActiveConversationId(created.id);
          setActiveConversationTitle(created.title);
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
        const streamStartedAt = performance.now();
        let firstTokenRecorded = false;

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
              let measuredTtft: number | undefined;
              if (!firstTokenRecorded && text.length > 0) {
                firstTokenRecorded = true;
                measuredTtft = Math.max(0, Math.round(performance.now() - streamStartedAt));
              }
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === currentAssistantId
                    ? {
                        ...m,
                        content: m.content + text,
                        ...(measuredTtft !== undefined ? { ttft_ms: measuredTtft } : {}),
                      }
                    : m
                )
              );
            },
            onTitle: ({ conversation_id, title }) => {
              listSeqRef.current += 1;
              setConversations((prev) =>
                prev.map((c) => (c.id === conversation_id ? { ...c, title } : c))
              );
              if (activeConversationIdRef.current === conversation_id) {
                setActiveConversationTitle(title);
              }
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
      const streamStartedAt = performance.now();
      let firstTokenRecorded = false;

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
              let measuredTtft: number | undefined;
              if (!firstTokenRecorded && text.length > 0) {
                firstTokenRecorded = true;
                measuredTtft = Math.max(0, Math.round(performance.now() - streamStartedAt));
              }
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === currentAssistantId
                    ? {
                        ...m,
                        content: m.content + text,
                        ...(measuredTtft !== undefined ? { ttft_ms: measuredTtft } : {}),
                      }
                    : m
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
    activeConversationTitle,
    messages,
    selectedModelId,
    selectedPersonaId,
    customSystemPrompt,
    pendingAttachments,
    isUploading,
    isStreaming,
    isLoadingConversation,
    isWakingBackend,
    wakeAttempt,
    wakeMaxAttempts: WAKE_RETRY_DELAYS_MS.length,
    wakeFailed,
    retryBackendBoot,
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
