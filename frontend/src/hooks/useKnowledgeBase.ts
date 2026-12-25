import { useCallback, useEffect, useRef, useState } from "react";
import {
  deleteKnowledgeDocument,
  fetchKnowledgeDocuments,
  isTransientWakeupError,
  loadDemoKnowledgeDocument,
  uploadKnowledgeDocument,
} from "../lib/api";
import { RAG_STORAGE_KEY } from "../lib/knowledge";
import type { KnowledgeDocument } from "../types/chat";
import { formatApiError } from "./streamHelpers";

function readInitialUseRag(): boolean {
  if (typeof window === "undefined") return true;
  try {
    return window.localStorage.getItem(RAG_STORAGE_KEY) !== "false";
  } catch {
    return true;
  }
}

function persistUseRag(enabled: boolean): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(RAG_STORAGE_KEY, enabled ? "true" : "false");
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
  const [useRag, setUseRagState] = useState<boolean>(() => readInitialUseRag());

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

  const setUseRag = useCallback((next: boolean) => {
    setUseRagState(next);
    persistUseRag(next);
  }, []);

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
    useRag,
    setUseRag,
    refreshDocuments,
    uploadDocument,
    loadDemoDocument,
    removeDocument,
    dismissError,
  };
}
