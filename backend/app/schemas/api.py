from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["off", "rag", "graphrag"]


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "marianne-chat"
    api_key_configured: bool


class ModelInfoResponse(BaseModel):
    id: str
    label: str
    short_label: str
    tier: str
    description: str
    quota_label: str
    supports_multimodal: bool
    supports_system_instruction: bool


class ModelsCatalogResponse(BaseModel):
    default_model: str = "auto"
    fallback_chain: list[str]
    flagship_models: list[str]
    models: list[ModelInfoResponse]


class PersonaResponse(BaseModel):
    id: str
    name: str
    short_name: str
    description: str
    system_prompt: str


class AttachmentResponse(BaseModel):
    id: str
    filename: str
    mime_type: str
    size_bytes: int
    is_image: bool
    has_extracted_text: bool
    is_knowledge_base: bool = False
    chunk_count: int = 0
    embedding_status: str = "none"
    created_at: datetime


class KnowledgeDocumentResponse(BaseModel):
    id: str
    filename: str
    mime_type: str
    size_bytes: int
    chunk_count: int
    embedding_status: str
    created_at: datetime


class RetrievedSourceResponse(BaseModel):
    index: int
    chunk_id: str
    attachment_id: str
    filename: str
    page_number: int | None = None
    excerpt: str
    score: float
    retrieval_mode: str


class GraphPathResponse(BaseModel):
    source_entity: str
    relation: str
    target_entity: str
    hop: int
    weight: float
    attachment_id: str
    filename: str
    evidence_chunk_id: str
    evidence_page: int | None = None
    evidence_excerpt: str


class GraphEntitySummaryResponse(BaseModel):
    name: str
    entity_type: str
    mention_count: int


class GraphEdgeSummaryResponse(BaseModel):
    source: str
    relation: str
    target: str
    weight: float
    page_number: int | None = None


class AttachmentGraphResponse(BaseModel):
    attachment_id: str
    filename: str
    entity_count: int
    edge_count: int
    top_entities: list[GraphEntitySummaryResponse] = Field(default_factory=list)
    top_edges: list[GraphEdgeSummaryResponse] = Field(default_factory=list)


class AttachmentTextResponse(BaseModel):
    id: str
    filename: str
    mime_type: str
    extracted_text: str | None = None
    available_on_disk: bool


class MessageResponse(BaseModel):
    id: str
    conversation_id: str
    role: str
    content: str
    model_used: str | None = None
    fallback_from: str | None = None
    created_at: datetime
    attachments: list[AttachmentResponse] = Field(default_factory=list)
    sources: list[RetrievedSourceResponse] = Field(default_factory=list)
    graph_paths: list[GraphPathResponse] = Field(default_factory=list)


class ConversationCreateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    persona_id: str | None = Field(default=None, max_length=64)
    system_prompt: str | None = Field(default=None, max_length=8000)
    model_id: str | None = Field(default=None, max_length=64)


class ConversationUpdateRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    persona_id: str | None = Field(default=None, max_length=64)
    system_prompt: str | None = Field(default=None, max_length=8000)
    model_id: str | None = Field(default=None, max_length=64)


class ConversationSummaryResponse(BaseModel):
    id: str
    title: str
    persona_id: str
    system_prompt: str | None = None
    model_id: str
    created_at: datetime
    updated_at: datetime


class ConversationDetailResponse(ConversationSummaryResponse):
    messages: list[MessageResponse] = Field(default_factory=list)


class SendMessageStreamRequest(BaseModel):
    content: str = Field(min_length=1, max_length=32000)
    attachment_ids: list[str] = Field(default_factory=list, max_length=8)
    model_id: str | None = Field(default=None, max_length=64)
    persona_id: str | None = Field(default=None, max_length=64)
    system_prompt: str | None = Field(default=None, max_length=8000)
    replace_message_id: str | None = Field(default=None, max_length=36)
    use_rag: bool = True
    retrieval_mode: RetrievalMode | None = None


class RegenerateMessageRequest(BaseModel):
    model_id: str | None = Field(default=None, max_length=64)
    persona_id: str | None = Field(default=None, max_length=64)
    system_prompt: str | None = Field(default=None, max_length=8000)
    use_rag: bool = True
    retrieval_mode: RetrievalMode | None = None
