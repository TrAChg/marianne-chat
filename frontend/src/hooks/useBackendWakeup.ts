import { useCallback, useEffect, useState, type Dispatch, type MutableRefObject, type SetStateAction } from "react";
import {
  fetchConversations,
  fetchHealth,
  fetchModels,
  fetchPersonas,
  isTransientWakeupError,
} from "../lib/api";
import type { ConversationSummary, ModelsCatalog, Persona } from "../types/chat";

const WAKE_SLOW_THRESHOLD_MS = 1500;
export const WAKE_RETRY_DELAYS_MS = [1500, 2500, 4000, 6000, 8000, 8000];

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

interface BootLoopOptions {
  signal: AbortSignal;
  isActive: () => boolean;
  clearSlowTimer: () => void;
  setWakingBackend: (waking: boolean) => void;
  setWakeAttempt: Dispatch<SetStateAction<number>>;
  setWakeFailed: Dispatch<SetStateAction<boolean>>;
  setModelsCatalog: Dispatch<SetStateAction<ModelsCatalog | null>>;
  setPersonas: Dispatch<SetStateAction<Persona[]>>;
  setConversations: Dispatch<SetStateAction<ConversationSummary[]>>;
  setErrorMessage: Dispatch<SetStateAction<string | null>>;
  searchQueryRef: MutableRefObject<string>;
  listSeqRef: MutableRefObject<number>;
  refreshConversations: (query?: string) => Promise<void>;
}

async function fetchBootPayload(
  attempt: number,
  options: BootLoopOptions
): Promise<void> {
  const { signal, isActive, clearSlowTimer } = options;
  if (attempt > 0) {
    await fetchHealth(signal);
  }
  if (!isActive() || signal.aborted) return;

  const bootSearchQuery = options.searchQueryRef.current;
  const initialListSeq = ++options.listSeqRef.current;

  const [catalog, personaList, convList] = await Promise.all([
    fetchModels(signal),
    fetchPersonas(signal),
    fetchConversations(bootSearchQuery, signal),
  ]);

  if (!isActive()) return;
  clearSlowTimer();
  options.setModelsCatalog(catalog);
  options.setPersonas(personaList);
  options.setWakingBackend(false);
  options.setWakeAttempt(0);
  options.setWakeFailed(false);
  options.setErrorMessage(null);

  if (options.searchQueryRef.current !== bootSearchQuery) {
    void options.refreshConversations(options.searchQueryRef.current);
  } else if (options.listSeqRef.current === initialListSeq) {
    options.setConversations(convList);
  }
}

async function runBootLoop(options: BootLoopOptions): Promise<void> {
  const { signal, isActive, clearSlowTimer, setWakingBackend } = options;
  options.setWakeFailed(false);
  options.setWakeAttempt(0);

  for (let attempt = 0; attempt <= WAKE_RETRY_DELAYS_MS.length; attempt += 1) {
    if (!isActive() || signal.aborted) return;

    if (attempt > 0) {
      setWakingBackend(true);
      options.setWakeAttempt(attempt);
      try {
        await waitWithSignal(WAKE_RETRY_DELAYS_MS[attempt - 1], signal);
      } catch {
        return;
      }
    }

    if (!isActive() || signal.aborted) return;

    try {
      await fetchBootPayload(attempt, options);
      return;
    } catch (err) {
      if (!isActive() || (err instanceof DOMException && err.name === "AbortError")) {
        return;
      }
      clearSlowTimer();
      if (isTransientWakeupError(err)) {
        if (attempt < WAKE_RETRY_DELAYS_MS.length) {
          setWakingBackend(true);
          continue;
        }
        setWakingBackend(false);
        options.setWakeFailed(true);
        return;
      }
      setWakingBackend(false);
      options.setErrorMessage(
        err instanceof Error ? err.message : "Impossible de contacter le serveur."
      );
      return;
    }
  }
}

interface UseBackendWakeupParams {
  setModelsCatalog: Dispatch<SetStateAction<ModelsCatalog | null>>;
  setPersonas: Dispatch<SetStateAction<Persona[]>>;
  setConversations: Dispatch<SetStateAction<ConversationSummary[]>>;
  setErrorMessage: Dispatch<SetStateAction<string | null>>;
  searchQueryRef: MutableRefObject<string>;
  listSeqRef: MutableRefObject<number>;
  isWakingBackendRef: MutableRefObject<boolean>;
  refreshConversations: (query?: string) => Promise<void>;
}

export function useBackendWakeup({
  setModelsCatalog,
  setPersonas,
  setConversations,
  setErrorMessage,
  searchQueryRef,
  listSeqRef,
  isWakingBackendRef,
  refreshConversations,
}: UseBackendWakeupParams) {
  const [isWakingBackend, setIsWakingBackend] = useState(false);
  const [wakeAttempt, setWakeAttempt] = useState(0);
  const [wakeFailed, setWakeFailed] = useState(false);
  const [bootGeneration, setBootGeneration] = useState(0);

  isWakingBackendRef.current = isWakingBackend;

  const retryBackendBoot = useCallback(() => {
    setWakeFailed(false);
    setErrorMessage(null);
    setBootGeneration((gen) => gen + 1);
  }, [setErrorMessage]);

  useEffect(() => {
    let active = true;
    const bootController = new AbortController();
    const setWakingBackend = (waking: boolean) => {
      isWakingBackendRef.current = waking;
      setIsWakingBackend(waking);
    };

    let slowTimer: number | null = window.setTimeout(() => {
      if (active) setWakingBackend(true);
    }, WAKE_SLOW_THRESHOLD_MS);

    const clearSlowTimer = () => {
      if (slowTimer !== null) {
        window.clearTimeout(slowTimer);
        slowTimer = null;
      }
    };

    void runBootLoop({
      signal: bootController.signal,
      isActive: () => active,
      clearSlowTimer,
      setWakingBackend,
      setWakeAttempt,
      setWakeFailed,
      setModelsCatalog,
      setPersonas,
      setConversations,
      setErrorMessage,
      searchQueryRef,
      listSeqRef,
      refreshConversations,
    });

    return () => {
      active = false;
      clearSlowTimer();
      bootController.abort();
    };
  }, [
    bootGeneration,
    isWakingBackendRef,
    listSeqRef,
    refreshConversations,
    searchQueryRef,
    setConversations,
    setErrorMessage,
    setModelsCatalog,
    setPersonas,
  ]);

  return {
    isWakingBackend,
    wakeAttempt,
    wakeMaxAttempts: WAKE_RETRY_DELAYS_MS.length,
    wakeFailed,
    retryBackendBoot,
  };
}
