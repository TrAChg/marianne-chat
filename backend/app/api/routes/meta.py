from fastapi import APIRouter, Depends

from app.api.deps import get_settings_dep
from app.core.config import MODEL_CATALOG, Settings
from app.core.personas import list_personas
from app.schemas.api import (
    HealthResponse,
    ModelInfoResponse,
    ModelsCatalogResponse,
    PersonaResponse,
)

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/health", response_model=HealthResponse)
async def health(settings: Settings = Depends(get_settings_dep)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="marianne-chat",
        api_key_configured=bool(settings.GEMINI_API_KEY),
    )


@router.get("/models", response_model=ModelsCatalogResponse)
async def get_models(settings: Settings = Depends(get_settings_dep)) -> ModelsCatalogResponse:
    fallback_chain = settings.resolve_model_chain("auto")
    flagship = [m for m in settings.FLAGSHIP_MODELS if m in MODEL_CATALOG]

    ordered_ids: list[str] = []
    for model_id in [*fallback_chain, *flagship]:
        if model_id not in ordered_ids and model_id in MODEL_CATALOG:
            ordered_ids.append(model_id)

    models = [
        ModelInfoResponse(
            id=MODEL_CATALOG[mid].id,
            label=MODEL_CATALOG[mid].label,
            short_label=MODEL_CATALOG[mid].short_label,
            tier=MODEL_CATALOG[mid].tier,
            description=MODEL_CATALOG[mid].description,
            quota_label=MODEL_CATALOG[mid].quota_label,
            supports_multimodal=MODEL_CATALOG[mid].supports_multimodal,
            supports_system_instruction=MODEL_CATALOG[mid].supports_system_instruction,
        )
        for mid in ordered_ids
    ]

    return ModelsCatalogResponse(
        default_model="auto",
        fallback_chain=fallback_chain,
        flagship_models=flagship,
        models=models,
    )


@router.get("/personas", response_model=list[PersonaResponse])
async def get_personas() -> list[PersonaResponse]:
    return [
        PersonaResponse(
            id=p.id,
            name=p.name,
            short_name=p.short_name,
            description=p.description,
            system_prompt=p.system_prompt,
        )
        for p in list_personas()
    ]
