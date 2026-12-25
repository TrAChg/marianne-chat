import type {
  AttachmentItem,
  AttachmentTextPayload,
  ConversationDetail,
  ConversationSummary,
  HealthStatus,
  KnowledgeDocument,
  ModelsCatalog,
  Persona,
  RetrievalMode,
} from "../types/chat";
import { getClientId } from "./clientId";
import { consumeSseResponse, type SseHandlers } from "./sse";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

export class ApiError extends Error {
  status: number;
  retryAfter?: number;

  constructor(message: string, status: number, retryAfter?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

export class AttachmentExpiredError extends ApiError {
  constructor(message = "Attachment file is no longer available on disk.") {
    super(message, 404);
    this.name = "AttachmentExpiredError";
  }
}

export function isAttachmentExpiredError(err: unknown): err is AttachmentExpiredError {
  return err instanceof AttachmentExpiredError;
}

function buildHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra);
  headers.set("X-Client-ID", getClientId());
  return headers;
}

async function parseErrorResponse(res: Response): Promise<ApiError> {
  const retryHeader = res.headers.get("Retry-After");
  const retryAfter = retryHeader ? Number.parseInt(retryHeader, 10) : undefined;

  try {
    const body = await res.json();
    if (typeof body?.detail === "string") {
      return new ApiError(body.detail, res.status, retryAfter);
    }
    if (typeof body?.detail?.message === "string") {
      return new ApiError(body.detail.message, res.status, body.detail.retry_after ?? retryAfter);
    }
  } catch {
    // Fall back to status text below when body is not JSON
  }

  return new ApiError(res.statusText || `HTTP ${res.status}`, res.status, retryAfter);
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = buildHeaders(init?.headers);
  if (init?.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers,
    credentials: "include",
  });

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  if (res.status === 204) {
    return undefined as T;
  }

  return (await res.json()) as T;
}

export function isTransientWakeupError(err: unknown): boolean {
  if (err instanceof ApiError) {
    return err.status === 0 || err.status === 502 || err.status === 503 || err.status === 504;
  }
  return err instanceof TypeError;
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthStatus> {
  return requestJson<HealthStatus>("/api/health", { signal });
}

export function fetchModels(signal?: AbortSignal): Promise<ModelsCatalog> {
  return requestJson<ModelsCatalog>("/api/models", { signal });
}

export function fetchPersonas(signal?: AbortSignal): Promise<Persona[]> {
  return requestJson<Persona[]>("/api/personas", { signal });
}

export function fetchConversations(
  query?: string,
  signal?: AbortSignal
): Promise<ConversationSummary[]> {
  const params = query?.trim() ? `?q=${encodeURIComponent(query.trim())}` : "";
  return requestJson<ConversationSummary[]>(`/api/conversations${params}`, { signal });
}

export function createConversation(
  payload?: {
    title?: string;
    persona_id?: string;
    system_prompt?: string | null;
    model_id?: string;
  },
  signal?: AbortSignal
): Promise<ConversationSummary> {
  return requestJson<ConversationSummary>("/api/conversations", {
    method: "POST",
    body: JSON.stringify(payload ?? {}),
    signal,
  });
}

export function fetchConversation(
  conversationId: string,
  signal?: AbortSignal
): Promise<ConversationDetail> {
  return requestJson<ConversationDetail>(`/api/conversations/${conversationId}`, { signal });
}

export function updateConversation(
  conversationId: string,
  payload: {
    title?: string;
    persona_id?: string;
    system_prompt?: string | null;
    model_id?: string;
  }
): Promise<ConversationSummary> {
  return requestJson<ConversationSummary>(`/api/conversations/${conversationId}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function deleteConversation(conversationId: string): Promise<void> {
  return requestJson<void>(`/api/conversations/${conversationId}`, {
    method: "DELETE",
  });
}

export function uploadAttachment(file: File): Promise<AttachmentItem> {
  const form = new FormData();
  form.append("file", file);
  return requestJson<AttachmentItem>("/api/files/upload", {
    method: "POST",
    body: form,
  });
}

export async function fetchAttachmentBlob(
  attachmentId: string,
  signal?: AbortSignal
): Promise<Blob> {
  const res = await fetch(`${API_BASE}/api/files/${encodeURIComponent(attachmentId)}/content`, {
    headers: buildHeaders(),
    credentials: "include",
    signal,
  });

  if (res.status === 404) {
    const parsed = await parseErrorResponse(res);
    throw new AttachmentExpiredError(parsed.message);
  }

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  return await res.blob();
}

export function fetchAttachmentText(
  attachmentId: string,
  signal?: AbortSignal
): Promise<AttachmentTextPayload> {
  return requestJson<AttachmentTextPayload>(
    `/api/files/${encodeURIComponent(attachmentId)}/text`,
    { signal }
  );
}

export function fetchKnowledgeDocuments(signal?: AbortSignal): Promise<KnowledgeDocument[]> {
  return requestJson<KnowledgeDocument[]>("/api/knowledge", { signal });
}

export function uploadKnowledgeDocument(file: File): Promise<KnowledgeDocument> {
  const form = new FormData();
  form.append("file", file);
  return requestJson<KnowledgeDocument>("/api/knowledge/upload", {
    method: "POST",
    body: form,
  });
}

export function loadDemoKnowledgeDocument(): Promise<KnowledgeDocument> {
  return requestJson<KnowledgeDocument>("/api/knowledge/demo", {
    method: "POST",
  });
}

export function deleteKnowledgeDocument(id: string): Promise<void> {
  return requestJson<void>(`/api/knowledge/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
}

export async function streamConversationMessage(
  conversationId: string,
  payload: {
    content: string;
    attachment_ids?: string[];
    model_id?: string;
    persona_id?: string;
    system_prompt?: string | null;
    replace_message_id?: string | null;
    use_rag?: boolean;
    retrieval_mode?: RetrievalMode;
  },
  handlers: SseHandlers,
  signal?: AbortSignal
): Promise<void> {
  const headers = buildHeaders({ "Content-Type": "application/json" });
  const res = await fetch(`${API_BASE}/api/conversations/${conversationId}/messages/stream`, {
    method: "POST",
    headers,
    credentials: "include",
    body: JSON.stringify(payload),
    signal,
  });

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  handlers.onOpen?.();
  await consumeSseResponse(res, handlers);
}

export async function regenerateConversationMessage(
  conversationId: string,
  messageId: string,
  payload: {
    model_id?: string;
    persona_id?: string;
    system_prompt?: string | null;
    use_rag?: boolean;
    retrieval_mode?: RetrievalMode;
  },
  handlers: SseHandlers,
  signal?: AbortSignal
): Promise<void> {
  const headers = buildHeaders({ "Content-Type": "application/json" });
  const res = await fetch(
    `${API_BASE}/api/conversations/${conversationId}/messages/${messageId}/regenerate`,
    {
      method: "POST",
      headers,
      credentials: "include",
      body: JSON.stringify(payload),
      signal,
    }
  );

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  handlers.onOpen?.();
  await consumeSseResponse(res, handlers);
}
