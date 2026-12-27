export interface ModelInfo {
  id: string;
  label: string;
  short_label: string;
  tier: "balanced" | "flagship" | "open" | string;
  description: string;
  quota_label: string;
  supports_multimodal: boolean;
  supports_system_instruction: boolean;
}

export interface ModelsCatalog {
  default_model: string;
  fallback_chain: string[];
  flagship_models: string[];
  models: ModelInfo[];
}

export interface Persona {
  id: string;
  name: string;
  short_name: string;
  description: string;
  system_prompt: string;
}

export interface AttachmentItem {
  id: string;
  filename: string;
  mime_type: string;
  size_bytes: number;
  is_image: boolean;
  has_extracted_text: boolean;
  is_knowledge_base?: boolean;
  chunk_count?: number;
  embedding_status?: string;
  created_at: string;
}

export interface KnowledgeDocument {
  id: string;
  filename: string;
  mime_type: string;
  size_bytes: number;
  chunk_count: number;
  embedding_status: string;
  created_at: string;
}

export type RetrievalMode = "off" | "rag" | "graphrag";

export interface RetrievedSource {
  index: number;
  chunk_id: string;
  attachment_id: string;
  filename: string;
  page_number: number | null;
  excerpt: string;
  score: number;
  retrieval_mode: string;
}

export interface GraphPathItem {
  source_entity: string;
  relation: string;
  target_entity: string;
  hop: number;
  weight: number;
  attachment_id: string;
  filename: string;
  evidence_chunk_id: string;
  evidence_page: number | null;
  evidence_excerpt: string;
}

export interface VisualPageItem {
  attachment_id: string;
  filename: string;
  page_number: number;
  reason?: string;
}

export interface AttachmentTextPayload {
  id: string;
  filename: string;
  mime_type: string;
  extracted_text: string | null;
  available_on_disk: boolean;
}

export interface HealthStatus {
  status: string;
  service: string;
  api_key_configured?: boolean;
}

export interface ChatMessage {
  id: string;
  conversation_id: string;
  role: "user" | "assistant";
  content: string;
  model_used?: string | null;
  fallback_from?: string | null;
  ttft_ms?: number | null;
  created_at: string;
  attachments: AttachmentItem[];
  sources?: RetrievedSource[];
  graph_paths?: GraphPathItem[];
  visual_pages?: VisualPageItem[];
  isStreaming?: boolean;
}

export interface ConversationSummary {
  id: string;
  title: string;
  persona_id: string;
  system_prompt: string | null;
  model_id: string;
  created_at: string;
  updated_at: string;
}

export interface ConversationDetail extends ConversationSummary {
  messages: ChatMessage[];
}

export interface FallbackNotice {
  modelUsed: string;
  fallbackFrom: string;
}

export interface StreamMetaPayload {
  conversation_id: string;
  user_message_id: string;
  assistant_message_id: string;
  model_used: string;
  requested_model: string;
  fallback_from: string | null;
}

export interface StreamSourcesPayload {
  sources: RetrievedSource[];
  graph_paths?: GraphPathItem[];
  visual_pages?: VisualPageItem[];
}

export interface StreamTokenPayload {
  text: string;
}

export interface StreamTitlePayload {
  conversation_id: string;
  title: string;
}

export interface StreamDonePayload {
  conversation_id: string;
  message_id: string;
  model_used: string | null;
  fallback_from: string | null;
  finish_reason: string;
}

export interface StreamErrorPayload {
  code: string;
  message: string;
}
