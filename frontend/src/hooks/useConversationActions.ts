import { useCallback, type Dispatch, type MutableRefObject, type SetStateAction } from "react";
import {
  deleteConversation,
  fetchConversation,
  fetchConversations,
  isTransientWakeupError,
  updateConversation,
  uploadAttachment,
} from "../lib/api";
import type {
  AttachmentItem,
  ChatMessage,
  ConversationSummary,
  FallbackNotice,
} from "../types/chat";
import { formatApiError } from "./streamHelpers";

export interface SessionStateRefs {
  abortControllerRef: MutableRefObject<AbortController | null>;
  isStreamingRef: MutableRefObject<boolean>;
  loadAbortControllerRef: MutableRefObject<AbortController | null>;
  loadSeqRef: MutableRefObject<number>;
  streamSeqRef: MutableRefObject<number>;
  listSeqRef: MutableRefObject<number>;
  activeConversationIdRef: MutableRefObject<string | null>;
  searchQueryRef: MutableRefObject<string>;
  isWakingBackendRef: MutableRefObject<boolean>;
}

export interface SessionStateSetters {
  setConversations: Dispatch<SetStateAction<ConversationSummary[]>>;
  setActiveConversationId: Dispatch<SetStateAction<string | null>>;
  setActiveConversationTitle: Dispatch<SetStateAction<string | null>>;
  setMessages: Dispatch<SetStateAction<ChatMessage[]>>;
  setSelectedModelId: Dispatch<SetStateAction<string>>;
  setSelectedPersonaId: Dispatch<SetStateAction<string>>;
  setCustomSystemPrompt: Dispatch<SetStateAction<string>>;
  setPendingAttachments: Dispatch<SetStateAction<AttachmentItem[]>>;
  setIsUploading: Dispatch<SetStateAction<boolean>>;
  setIsStreaming: Dispatch<SetStateAction<boolean>>;
  setIsLoadingConversation: Dispatch<SetStateAction<boolean>>;
  setFallbackNotice: Dispatch<SetStateAction<FallbackNotice | null>>;
  setErrorMessage: Dispatch<SetStateAction<string | null>>;
}

function findLatestFallbackNotice(messages: ChatMessage[]): FallbackNotice | null {
  const latest = [...messages]
    .reverse()
    .find((m) => m.role === "assistant" && m.fallback_from && m.model_used);
  if (latest?.fallback_from && latest.model_used) {
    return { modelUsed: latest.model_used, fallbackFrom: latest.fallback_from };
  }
  return null;
}

async function performRefreshConversations(
  query: string | undefined,
  refs: SessionStateRefs,
  setters: SessionStateSetters
): Promise<void> {
  const requestSeq = ++refs.listSeqRef.current;
  try {
    const list = await fetchConversations(query ?? refs.searchQueryRef.current);
    if (refs.listSeqRef.current !== requestSeq) return;
    setters.setConversations(list);
  } catch (err) {
    if (refs.listSeqRef.current !== requestSeq) return;
    if (refs.isWakingBackendRef.current && isTransientWakeupError(err)) return;
    setters.setErrorMessage(
      err instanceof Error ? err.message : "Impossible de charger l'historique."
    );
  }
}

async function performReconcileMessages(
  targetConversationId: string,
  expectedLoadSeq: number,
  expectedStreamSeq: number,
  refs: SessionStateRefs,
  setters: SessionStateSetters
): Promise<void> {
  try {
    const detail = await fetchConversation(targetConversationId);
    if (
      refs.loadSeqRef.current !== expectedLoadSeq ||
      refs.streamSeqRef.current !== expectedStreamSeq
    ) {
      return;
    }
    if (refs.activeConversationIdRef.current === detail.id) {
      setters.setActiveConversationTitle(detail.title);
    }
    setters.setMessages(detail.messages);
  } catch {
    return;
  }
}

function performStartNewChat(refs: SessionStateRefs, setters: SessionStateSetters): void {
  refs.loadSeqRef.current += 1;
  refs.streamSeqRef.current += 1;
  refs.loadAbortControllerRef.current?.abort();
  refs.loadAbortControllerRef.current = null;
  refs.abortControllerRef.current?.abort();
  refs.abortControllerRef.current = null;
  refs.isStreamingRef.current = false;
  setters.setIsLoadingConversation(false);
  setters.setIsStreaming(false);
  refs.activeConversationIdRef.current = null;
  setters.setActiveConversationId(null);
  setters.setActiveConversationTitle(null);
  setters.setMessages([]);
  setters.setPendingAttachments([]);
  setters.setFallbackNotice(null);
  setters.setErrorMessage(null);
}

async function performSelectConversation(
  conversationId: string,
  refs: SessionStateRefs,
  setters: SessionStateSetters
): Promise<void> {
  const requestSeq = ++refs.loadSeqRef.current;
  refs.streamSeqRef.current += 1;
  refs.loadAbortControllerRef.current?.abort();
  const loadController = new AbortController();
  refs.loadAbortControllerRef.current = loadController;

  refs.abortControllerRef.current?.abort();
  refs.abortControllerRef.current = null;
  refs.isStreamingRef.current = false;
  setters.setIsStreaming(false);
  setters.setErrorMessage(null);
  setters.setIsLoadingConversation(true);

  try {
    const detail = await fetchConversation(conversationId, loadController.signal);
    if (refs.loadSeqRef.current !== requestSeq) return;
    refs.activeConversationIdRef.current = detail.id;
    setters.setActiveConversationId(detail.id);
    setters.setActiveConversationTitle(detail.title);
    setters.setMessages(detail.messages);
    setters.setSelectedModelId(detail.model_id);
    setters.setSelectedPersonaId(detail.persona_id);
    setters.setCustomSystemPrompt(detail.system_prompt ?? "");
    setters.setPendingAttachments([]);
    setters.setFallbackNotice(findLatestFallbackNotice(detail.messages));
  } catch (err) {
    if (
      refs.loadSeqRef.current !== requestSeq ||
      (err instanceof DOMException && err.name === "AbortError")
    ) {
      return;
    }
    setters.setErrorMessage(
      err instanceof Error ? err.message : "Impossible d'ouvrir la conversation."
    );
  } finally {
    if (refs.loadSeqRef.current === requestSeq) {
      refs.loadAbortControllerRef.current = null;
      setters.setIsLoadingConversation(false);
    }
  }
}

async function performRenameConversation(
  conversationId: string,
  title: string,
  refs: SessionStateRefs,
  setters: SessionStateSetters
): Promise<void> {
  const trimmed = title.trim();
  if (!trimmed) return;
  try {
    const updated = await updateConversation(conversationId, { title: trimmed });
    refs.listSeqRef.current += 1;
    setters.setConversations((prev) =>
      prev.map((c) => (c.id === conversationId ? { ...c, ...updated } : c))
    );
    if (refs.activeConversationIdRef.current === conversationId) {
      setters.setActiveConversationTitle(updated.title);
    }
  } catch (err) {
    setters.setErrorMessage(err instanceof Error ? err.message : "Échec du renommage.");
  }
}

async function performUploadFiles(
  files: FileList | File[],
  setters: SessionStateSetters
): Promise<void> {
  const fileList = Array.from(files);
  if (fileList.length === 0) return;
  setters.setIsUploading(true);
  setters.setErrorMessage(null);
  try {
    const uploaded: AttachmentItem[] = [];
    for (const file of fileList) {
      uploaded.push(await uploadAttachment(file));
    }
    setters.setPendingAttachments((prev) => [...prev, ...uploaded]);
  } catch (err) {
    setters.setErrorMessage(formatApiError(err, "Échec du téléversement du fichier."));
  } finally {
    setters.setIsUploading(false);
  }
}

async function patchConversationSetting(
  conversationId: string | null,
  payload: { model_id?: string; persona_id?: string; system_prompt?: string | null },
  fallbackError: string,
  refs: SessionStateRefs,
  setters: SessionStateSetters
): Promise<void> {
  if (!conversationId) return;
  try {
    const updated = await updateConversation(conversationId, payload);
    refs.listSeqRef.current += 1;
    setters.setConversations((prev) =>
      prev.map((c) => (c.id === conversationId ? { ...c, ...updated } : c))
    );
  } catch (err) {
    setters.setErrorMessage(err instanceof Error ? err.message : fallbackError);
  }
}

export function useConversationActions(
  activeConversationId: string | null,
  refs: SessionStateRefs,
  setters: SessionStateSetters
) {
  const refreshConversations = useCallback(
    (query?: string) => performRefreshConversations(query, refs, setters),
    [refs, setters]
  );

  const reconcileConversationMessages = useCallback(
    (id: string, loadSeq: number, streamSeq: number) =>
      performReconcileMessages(id, loadSeq, streamSeq, refs, setters),
    [refs, setters]
  );

  const startNewChat = useCallback(() => performStartNewChat(refs, setters), [refs, setters]);

  const selectConversation = useCallback(
    (id: string) => performSelectConversation(id, refs, setters),
    [refs, setters]
  );

  const renameConversation = useCallback(
    (id: string, title: string) => performRenameConversation(id, title, refs, setters),
    [refs, setters]
  );

  const removeConversation = useCallback(
    async (id: string) => {
      try {
        await deleteConversation(id);
        refs.listSeqRef.current += 1;
        setters.setConversations((prev) => prev.filter((c) => c.id !== id));
        if (activeConversationId === id) startNewChat();
      } catch (err) {
        setters.setErrorMessage(err instanceof Error ? err.message : "Échec de la suppression.");
      }
    },
    [activeConversationId, refs, setters, startNewChat]
  );

  const changeModel = useCallback(
    async (modelId: string) => {
      setters.setSelectedModelId(modelId);
      await patchConversationSetting(
        activeConversationId,
        { model_id: modelId },
        "Échec du changement de modèle.",
        refs,
        setters
      );
    },
    [activeConversationId, refs, setters]
  );

  const changePersona = useCallback(
    async (personaId: string) => {
      setters.setSelectedPersonaId(personaId);
      await patchConversationSetting(
        activeConversationId,
        { persona_id: personaId },
        "Échec du changement de persona.",
        refs,
        setters
      );
    },
    [activeConversationId, refs, setters]
  );

  const saveCustomSystemPrompt = useCallback(
    async (prompt: string) => {
      setters.setCustomSystemPrompt(prompt);
      await patchConversationSetting(
        activeConversationId,
        { system_prompt: prompt.trim() || null },
        "Échec de l'enregistrement du prompt système.",
        refs,
        setters
      );
    },
    [activeConversationId, refs, setters]
  );

  const uploadFiles = useCallback(
    (files: FileList | File[]) => performUploadFiles(files, setters),
    [setters]
  );

  const removePendingAttachment = useCallback(
    (id: string) => setters.setPendingAttachments((prev) => prev.filter((item) => item.id !== id)),
    [setters]
  );

  return {
    refreshConversations,
    reconcileConversationMessages,
    startNewChat,
    selectConversation,
    renameConversation,
    removeConversation,
    changeModel,
    changePersona,
    saveCustomSystemPrompt,
    uploadFiles,
    removePendingAttachment,
  };
}
