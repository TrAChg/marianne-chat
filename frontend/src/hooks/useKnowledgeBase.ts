import { useCallback, useEffect, useRef, useState } from "react";
import {
  deleteKnowledgeDocument,
  fetchKnowledgeDocuments,
  isTransientWakeupError,
  loadDemoKnowledgeDocument,
  uploadKnowledgeDocument,
} from "../lib/api";
import { RAG_STORAGE_KEY, RETRIEVAL_MODE_STORAGE_KEY } from "../lib/knowledge";
import type { KnowledgeDocument, RetrievalMode } from "../types/chat";
import { formatApiError } from "./streamHelpers";

function readInitialRetrievalMode(): RetrievalMode {
  if (typeof window === "undefined") return "graphrag";
  try {
    const storedMode = window.localStorage.getItem(RETRIEVAL_MODE_STORAGE_KEY);
    if (storedMode === "off" || storedMode === "graphrag") {
      return storedMode;
    }
    if (storedMode === "rag") {
      window.localStorage.setItem(RETRIEVAL_MODE_STORAGE_KEY, "graphrag");
      return "graphrag";
    }
    return window.localStorage.getItem(RAG_STORAGE_KEY) === "false" ? "off" : "graphrag";
  } catch {
    return "graphrag";
  }
}

function persistRetrievalMode(mode: RetrievalMode): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(RETRIEVAL_MODE_STORAGE_KEY, mode);
    window.localStorage.setItem(RAG_STORAGE_KEY, mode === "off" ? "false" : "true");
  } catch {
    return;
  }
}

function upsertKnowledgeDocument(
  prev: KnowledgeDocument[],
  doc: KnowledgeDocument
): KnowledgeDocument[] {
  return [doc, ...prev.filter((item) => item.id !== doc.id)];
}

export interface UseKnowledgeBaseOptions {
  isWakingBackend?: boolean;
  isBackendReady?: boolean;
}

const INDEXING_POLL_INTERVAL_MS = 4000;
const INDEXING_POLL_MAX_ATTEMPTS = 25;

export function useKnowledgeBase({
  isWakingBackend = false,
  isBackendReady = true,
}: UseKnowledgeBaseOptions = {}) {
  const [documents, setDocuments] = useState<KnowledgeDocument[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [isLoadingDemo, setIsLoadingDemo] = useState(false);
  const [deletingIds, setDeletingIds] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [retrievalMode, setRetrievalModeState] = useState<RetrievalMode>(() =>
    readInitialRetrievalMode()
  );

  const loadSeqRef = useRef(0);
  const isWakingRef = useRef(isWakingBackend);
  isWakingRef.current = isWakingBackend;
  const isUploadingRef = useRef(false);
  const isLoadingDemoRef = useRef(false);
  const deletingIdsRef = useRef<Set<string>>(new Set());

  const invalidatePendingRefresh = useCallback(() => {
    loadSeqRef.current += 1;
    setIsLoading(false);
  }, []);

  const setRetrievalMode = useCallback((next: RetrievalMode) => {
    setRetrievalModeState(next);
    persistRetrievalMode(next);
  }, []);

  const setUseRag = useCallback(
    (next: boolean) => {
      setRetrievalMode(next ? "graphrag" : "off");
    },
    [setRetrievalMode]
  );

  const refreshDocuments = useCallback(async (signal?: AbortSignal) => {
    const seq = ++loadSeqRef.current;
    setIsLoading(true);
    try {
      const list = await fetchKnowledgeDocuments(signal);
      if (loadSeqRef.current !== seq) return;
      setDocuments(list);
      setError(null);
    } catch (err) {
      if (
        loadSeqRef.current !== seq ||
        (err instanceof DOMException && err.name === "AbortError")
      ) {
        return;
      }
      if (isWakingRef.current && isTransientWakeupError(err)) return;
      setError(formatApiError(err, "Impossible de charger la base documentaire."));
    } finally {
      if (loadSeqRef.current === seq) {
        setIsLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    if (!isBackendReady || isWakingBackend) return;
    const controller = new AbortController();
    void refreshDocuments(controller.signal);
    return () => controller.abort();
  }, [isBackendReady, isWakingBackend, refreshDocuments]);

  const indexingDocKey = documents
    .filter((doc) => doc.embedding_status === "indexing")
    .map((doc) => doc.id)
    .sort()
    .join("\0");

  useEffect(() => {
    if (!isBackendReady || isWakingBackend || !indexingDocKey) return;
    let pollCount = 0;
    let consecutiveErrors = 0;
    let activeController: AbortController | null = null;
    let timerId: number | null = null;
    let cancelled = false;

    const scheduleNext = () => {
      if (cancelled || pollCount >= INDEXING_POLL_MAX_ATTEMPTS || consecutiveErrors >= 3) {
        return;
      }
      timerId = window.setTimeout(() => {
        timerId = null;
        if (cancelled) return;
        pollCount += 1;
        const controller = new AbortController();
        activeController = controller;
        const seq = loadSeqRef.current;

        void fetchKnowledgeDocuments(controller.signal)
          .then((list) => {
            if (cancelled) return;
            consecutiveErrors = 0;
            if (loadSeqRef.current === seq) {
              setDocuments(list);
            }
          })
          .catch((err) => {
            if (cancelled || (err instanceof DOMException && err.name === "AbortError")) return;
            consecutiveErrors += 1;
          })
          .finally(() => {
            if (activeController === controller) {
              activeController = null;
            }
            scheduleNext();
          });
      }, INDEXING_POLL_INTERVAL_MS);
    };

    scheduleNext();

    return () => {
      cancelled = true;
      if (timerId !== null) {
        window.clearTimeout(timerId);
      }
      activeController?.abort();
    };
  }, [isBackendReady, isWakingBackend, indexingDocKey]);

  const uploadDocument = useCallback(
    async (file: File): Promise<KnowledgeDocument | null> => {
      if (isUploadingRef.current) return null;
      isUploadingRef.current = true;
      setIsUploading(true);
      setError(null);
      try {
        const uploaded = await uploadKnowledgeDocument(file);
        invalidatePendingRefresh();
        setDocuments((prev) => upsertKnowledgeDocument(prev, uploaded));
        return uploaded;
      } catch (err) {
        setError(formatApiError(err, "Échec du téléversement dans la base documentaire."));
        return null;
      } finally {
        isUploadingRef.current = false;
        setIsUploading(false);
      }
    },
    [invalidatePendingRefresh]
  );

  const loadDemoDocument = useCallback(async (): Promise<KnowledgeDocument | null> => {
    if (isLoadingDemoRef.current) return null;
    isLoadingDemoRef.current = true;
    setIsLoadingDemo(true);
    setError(null);
    try {
      const demoDoc = await loadDemoKnowledgeDocument();
      invalidatePendingRefresh();
      setDocuments((prev) => upsertKnowledgeDocument(prev, demoDoc));
      return demoDoc;
    } catch (err) {
      setError(formatApiError(err, "Impossible de charger le document de démo."));
      return null;
    } finally {
      isLoadingDemoRef.current = false;
      setIsLoadingDemo(false);
    }
  }, [invalidatePendingRefresh]);

  const removeDocument = useCallback(
    async (id: string): Promise<void> => {
      if (deletingIdsRef.current.has(id)) return;
      deletingIdsRef.current.add(id);
      setDeletingIds((prev) => (prev.includes(id) ? prev : [...prev, id]));
      setError(null);
      try {
        await deleteKnowledgeDocument(id);
        invalidatePendingRefresh();
        setDocuments((prev) => prev.filter((item) => item.id !== id));
      } catch (err) {
        setError(formatApiError(err, "Impossible de supprimer le document."));
      } finally {
        deletingIdsRef.current.delete(id);
        setDeletingIds((prev) => prev.filter((itemId) => itemId !== id));
      }
    },
    [invalidatePendingRefresh]
  );

  const dismissError = useCallback(() => setError(null), []);

  return {
    documents,
    isLoading,
    isUploading,
    isLoadingDemo,
    deletingIds,
    error,
    retrievalMode,
    setRetrievalMode,
    useRag: retrievalMode !== "off",
    setUseRag,
    refreshDocuments,
    uploadDocument,
    loadDemoDocument,
    removeDocument,
    dismissError,
  };
}
