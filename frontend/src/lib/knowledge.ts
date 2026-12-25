import type { AttachmentItem, KnowledgeDocument, RetrievedSource } from "../types/chat";

export const RAG_STORAGE_KEY = "marianne_use_rag";

export function inferMimeTypeFromFilename(filename: string): string {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".pdf")) return "application/pdf";
  if (lower.endsWith(".md") || lower.endsWith(".markdown")) return "text/markdown";
  return "text/plain";
}

export function formatEmbeddingStatus(status: string): string {
  if (status === "indexed") return "Hybride";
  if (status === "partial") return "Hybride (partiel)";
  if (status === "bm25_only") return "BM25";
  return "Non indexé";
}

export function formatRetrievalMode(mode: string): string {
  return mode === "hybrid" || mode === "dense" ? "Hybride" : "BM25";
}

export function resolveSourcesRetrievalLabel(sources: RetrievedSource[]): string {
  const usesDense = sources.some(
    (source) => source.retrieval_mode === "hybrid" || source.retrieval_mode === "dense"
  );
  return usesDense ? "Hybride" : "BM25";
}

export function knowledgeDocumentToAttachment(doc: KnowledgeDocument): AttachmentItem {
  return {
    id: doc.id,
    filename: doc.filename,
    mime_type: doc.mime_type,
    size_bytes: doc.size_bytes,
    is_image: false,
    has_extracted_text: doc.chunk_count > 0 || doc.embedding_status !== "none",
    is_knowledge_base: true,
    chunk_count: doc.chunk_count,
    embedding_status: doc.embedding_status,
    created_at: doc.created_at,
  };
}

export function sourceToAttachment(
  source: RetrievedSource,
  knownAttachments: AttachmentItem[] = []
): AttachmentItem {
  const matched = knownAttachments.find((item) => item.id === source.attachment_id);
  if (matched) return matched;

  return {
    id: source.attachment_id,
    filename: source.filename,
    mime_type: inferMimeTypeFromFilename(source.filename),
    size_bytes: 0,
    is_image: false,
    has_extracted_text: true,
    created_at: "",
  };
}
