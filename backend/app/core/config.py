from dataclasses import dataclass
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    short_label: str
    tier: str
    description: str
    quota_label: str
    supports_multimodal: bool
    supports_system_instruction: bool


MODEL_CATALOG: dict[str, ModelSpec] = {
    "gemini-3.5-flash-lite": ModelSpec(
        id="gemini-3.5-flash-lite",
        label="Gemini 3.5 Flash-Lite",
        short_label="Flash-Lite 3.5",
        tier="balanced",
        description="Primary high-quota multimodal model",
        quota_label="500 RPD · 250K TPM",
        supports_multimodal=True,
        supports_system_instruction=True,
    ),
    "gemini-3.1-flash-lite": ModelSpec(
        id="gemini-3.1-flash-lite",
        label="Gemini 3.1 Flash-Lite",
        short_label="Flash-Lite 3.1",
        tier="balanced",
        description="Secondary high-quota multimodal fallback",
        quota_label="500 RPD · 250K TPM",
        supports_multimodal=True,
        supports_system_instruction=True,
    ),
    "gemma-4-31b-it": ModelSpec(
        id="gemma-4-31b-it",
        label="Gemma 4 31B",
        short_label="Gemma 31B",
        tier="open",
        description="High-availability open-weights text fallback",
        quota_label="14.4K RPD · 30 RPM",
        supports_multimodal=False,
        supports_system_instruction=False,
    ),
    "gemma-4-26b-a4b-it": ModelSpec(
        id="gemma-4-26b-a4b-it",
        label="Gemma 4 26B A4B",
        short_label="Gemma 26B",
        tier="open",
        description="Lightweight open-weights text fallback",
        quota_label="14.4K RPD · 30 RPM",
        supports_multimodal=False,
        supports_system_instruction=False,
    ),
    "gemini-3.8-flash": ModelSpec(
        id="gemini-3.8-flash",
        label="Gemini 3.8 Flash",
        short_label="Flash 3.8",
        tier="flagship",
        description="Flagship speed and reasoning (auto-falls back on quota)",
        quota_label="20 RPD · 250K TPM",
        supports_multimodal=True,
        supports_system_instruction=True,
    ),
    "gemini-4-hydrogen": ModelSpec(
        id="gemini-4-hydrogen",
        label="Gemini 4 Hydrogen",
        short_label="Hydrogen 4",
        tier="flagship",
        description="Flagship reasoning model (auto-falls back on quota)",
        quota_label="20 RPD · 250K TPM",
        supports_multimodal=True,
        supports_system_instruction=True,
    ),
}

DEFAULT_FALLBACK_CHAIN: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
)

FLAGSHIP_MODEL_IDS: tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
)


def model_supports_multimodal(model_id: str) -> bool:
    spec = MODEL_CATALOG.get(model_id)
    return spec.supports_multimodal if spec else True


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    GEMINI_API_KEY: str = ""
    DATABASE_URL: str = "sqlite+aiosqlite:///./marianne_chat.db"
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"
    TRUST_PROXY_HEADERS: bool = False
    TRUSTED_PROXY_HOPS: int = Field(default=1, ge=1)
    RATE_LIMIT_PER_MINUTE: int = 15
    RATE_LIMIT_PER_DAY: int = 100
    MAX_UPLOAD_MB: int = 30
    UPLOAD_DIR: str = "./uploads"
    LLM_FIRST_TOKEN_TIMEOUT_SECONDS: float = 20.0
    LLM_REQUEST_TIMEOUT_SECONDS: float = 90.0
    EMBEDDING_MODEL: str = "gemini-embedding-001"
    EMBEDDING_DIM: int = 768
    RAG_TOP_K: int = 10
    RAG_MAX_CHUNKS_PER_DOC: int = 4000
    DEFAULT_MODEL_CHAIN: list[str] = Field(default_factory=lambda: list(DEFAULT_FALLBACK_CHAIN))
    FLAGSHIP_MODELS: list[str] = Field(default_factory=lambda: list(FLAGSHIP_MODEL_IDS))

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_MB * 1024 * 1024

    def resolve_model_chain(self, requested_model: str | None) -> list[str]:
        base_chain = [m for m in self.DEFAULT_MODEL_CHAIN if m in MODEL_CATALOG]
        if not base_chain:
            base_chain = list(DEFAULT_FALLBACK_CHAIN)

        if not requested_model or requested_model == "auto":
            return base_chain

        if requested_model not in MODEL_CATALOG:
            return base_chain

        chain = [requested_model]
        for candidate in base_chain:
            if candidate not in chain:
                chain.append(candidate)
        return chain


@lru_cache
def get_settings() -> Settings:
    return Settings()
