from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import (
    enforce_rate_limit,
    get_db,
    get_db_manager,
    get_embedding_service,
    get_file_processor,
    get_settings_dep,
    schedule_background_task,
)
from app.core.config import Settings
from app.core.session import resolve_client_id
from app.db.database import DatabaseManager
from app.db.models import Attachment
from app.schemas.api import KnowledgeDocumentResponse
from app.services.file_processor import FileProcessor
from app.services.rag_embeddings import EmbeddingService
from app.services.rag_store import (
    backfill_attachment_embeddings,
    delete_chunks_for_attachment,
    index_attachment_fast,
)

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])

DEMO_DOC_FILENAME = "Guide_Marianne_Chat_Demo.md"
DEMO_DOC_MIME_TYPE = "text/markdown"
DEMO_DOC_CONTENT = """[Page 1]
# Guide de référence — Marianne Chat (Architecture & Souveraineté)

Marianne Chat est un assistant conversationnel multimodal conçu pour démontrer une architecture \
web sobre, fiable et inspirée des standards de design institutionnels français. Le backend repose \
sur FastAPI, SQLAlchemy asynchrone et SQLite en mode WAL afin de fonctionner confortablement dans \
les limites strictes d'un hébergement léger (Render Free Tier, 512 Mo de RAM).

## Isolation stricte par session
Chaque visiteur dispose d'un identifiant de session isolé (`client_id`) transmis par en-tête \
`X-Client-ID` ou cookie `HttpOnly` (`marianne_client_id`). Toutes les conversations, pièces \
jointes, documents de la Base documentaire et fragments indexés sont cloisonnés par `client_id` : \
un utilisateur ne peut ni lire, ni interroger, ni supprimer les données d'une autre session.

## Sécurité et conformité HTTP
Le serveur applique des en-têtes de sécurité dédiés (`X-Content-Type-Options: nosniff`, \
`X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`), un limiteur de débit \
à fenêtre glissante par adresse IP (15 requêtes/minute et 100 requêtes/jour par défaut) ainsi \
qu'une validation stricte des fichiers téléversés (PDF, TXT, MD, PNG, JPEG, WEBP jusqu'à 30 Mo).

[Page 2]
# Routage multi-modèles et personas métier

Pour garantir une haute disponibilité sur l'offre gratuite de Google AI Studio, Marianne Chat \
enchaîne automatiquement plusieurs modèles en cas de dépassement de quota (HTTP 429), \
d'indisponibilité temporaire (HTTP 503) ou de délai de premier jeton dépassé (20 secondes).

## Chaîne de secours par défaut
1. **Gemini 3.5 Flash-Lite** : modèle multimodal principal à fort quota (500 requêtes/jour, \
250K jetons/minute).
2. **Gemini 3.1 Flash-Lite** : modèle multimodal secondaire en cas de saturation du premier.
3. **Gemma 4 31B** : modèle ouvert haute disponibilité (14 400 requêtes/jour) utilisé en repli \
texte lorsque les quotas Gemini sont saturés.
4. **Gemma 4 26B A4B** : repli léger supplémentaire garantissant la continuité du service.

Deux modèles phares (**Gemini 3.8 Flash** et **Gemini 4 Hydrogen**) restent sélectionnables à la \
demande et basculent automatiquement vers la chaîne de secours si leur quota quotidien (20 RPD) \
est atteint. Quatre personas spécialisés adaptent le ton : *Assistant Général*, *Ingénieur IA & \
Code*, *Rédaction Académique & Administrative* et *Analyse de Documents*.

[Page 3]
# Moteur RAG Hybride et citations vérifiables

La Base documentaire de Marianne Chat indexe automatiquement les documents PDF, TXT et Markdown \
partagés entre toutes les conversations de la session, ainsi que les fichiers joints directement \
dans le fil de discussion. L'utilisateur peut activer ou désactiver le RAG à chaque requête via le \
paramètre `use_rag`.

## Recherche hybride BM25 + vecteurs et fusion RRF
- **Découpage sémantique par page** : les textes sont segmentés en blocs d'environ 1400 caractères \
avec un chevauchement de 200 caractères (plafond de 1500 blocs par document), en conservant le \
numéro de page `[Page N]` pour des citations précises.
- **Branche lexicale SQLite FTS5** : l'index virtuel `document_chunks_fts` utilise le tokenizer \
`unicode61 remove_diacritics 2`, permettant une recherche BM25 insensible aux accents français \
et résistante aux caractères spéciaux.
- **Branche vectorielle dense** : les fragments sont encodés avec `gemini-embedding-001` en 768 \
dimensions, normalisés L2 et stockés en `float32` compact (sans NumPy). En cas d'erreur réseau ou \
de quota sur l'API d'embeddings, le moteur bascule automatiquement en mode `bm25_only`.
- **Fusion RRF et défense contre l'injection de prompt** : les deux classements sont combinés par \
Reciprocal Rank Fusion (`1 / (60 + rang)`). Les 6 meilleurs extraits sont transmis dans une balise \
`<retrieved_context>` traitée comme donnée non fiable, avec citations numérotées `[1]`, `[2]` \
persistées dans l'historique.
"""


def _to_knowledge_response(att: Attachment) -> KnowledgeDocumentResponse:
    return KnowledgeDocumentResponse(
        id=att.id,
        filename=att.filename,
        mime_type=att.mime_type,
        size_bytes=att.size_bytes,
        chunk_count=att.chunk_count,
        embedding_status=att.embedding_status,
        created_at=att.created_at,
    )


@router.get("", response_model=list[KnowledgeDocumentResponse])
async def list_knowledge_documents(
    client_id: str = Depends(resolve_client_id),
    db: AsyncSession = Depends(get_db),
) -> list[KnowledgeDocumentResponse]:
    stmt = (
        select(Attachment)
        .where(
            Attachment.client_id == client_id,
            Attachment.is_knowledge_base.is_(True),
        )
        .order_by(Attachment.created_at.desc(), Attachment.id.desc())
    )
    docs = (await db.execute(stmt)).scalars().all()
    return [_to_knowledge_response(doc) for doc in docs]


@router.post(
    "/upload",
    response_model=KnowledgeDocumentResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_rate_limit)],
)
async def upload_knowledge_document(
    request: Request,
    file: UploadFile = File(...),
    client_id: str = Depends(resolve_client_id),
    db: AsyncSession = Depends(get_db),
    db_manager: DatabaseManager = Depends(get_db_manager),
    file_processor: FileProcessor = Depends(get_file_processor),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    settings: Settings = Depends(get_settings_dep),
) -> KnowledgeDocumentResponse:
    processed = await file_processor.process_upload(file, client_id, allow_images=False)

    attachment = Attachment(
        id=processed.attachment_id,
        client_id=client_id,
        filename=processed.filename,
        mime_type=processed.mime_type,
        size_bytes=processed.size_bytes,
        storage_path=processed.storage_path,
        extracted_text=processed.extracted_text,
        outline_json=processed.outline_json,
        is_knowledge_base=True,
    )
    db.add(attachment)
    await index_attachment_fast(
        db,
        attachment,
        embedding_service,
        max_chunks=settings.RAG_MAX_CHUNKS_PER_DOC,
    )
    await db.commit()
    await db.refresh(attachment)
    if attachment.embedding_status == "indexing":
        schedule_background_task(
            request,
            backfill_attachment_embeddings(db_manager, attachment.id, embedding_service),
        )
    return _to_knowledge_response(attachment)


@router.post(
    "/demo",
    response_model=KnowledgeDocumentResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def load_demo_knowledge_document(
    request: Request,
    response: Response,
    client_id: str = Depends(resolve_client_id),
    db: AsyncSession = Depends(get_db),
    db_manager: DatabaseManager = Depends(get_db_manager),
    file_processor: FileProcessor = Depends(get_file_processor),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    settings: Settings = Depends(get_settings_dep),
) -> KnowledgeDocumentResponse:
    stmt = (
        select(Attachment)
        .where(
            Attachment.client_id == client_id,
            Attachment.is_knowledge_base.is_(True),
            Attachment.filename == DEMO_DOC_FILENAME,
        )
        .order_by(Attachment.created_at.desc(), Attachment.id.desc())
        .limit(1)
    )
    existing = (await db.execute(stmt)).scalars().first()
    if existing is not None:
        response.status_code = status.HTTP_200_OK
        return _to_knowledge_response(existing)

    processed = await file_processor.save_text_document(
        client_id=client_id,
        filename=DEMO_DOC_FILENAME,
        content=DEMO_DOC_CONTENT,
        mime_type=DEMO_DOC_MIME_TYPE,
    )
    attachment = Attachment(
        id=processed.attachment_id,
        client_id=client_id,
        filename=processed.filename,
        mime_type=processed.mime_type,
        size_bytes=processed.size_bytes,
        storage_path=processed.storage_path,
        extracted_text=processed.extracted_text,
        outline_json=processed.outline_json,
        is_knowledge_base=True,
    )
    db.add(attachment)
    await index_attachment_fast(
        db,
        attachment,
        embedding_service,
        max_chunks=settings.RAG_MAX_CHUNKS_PER_DOC,
    )
    await db.commit()
    await db.refresh(attachment)
    if attachment.embedding_status == "indexing":
        schedule_background_task(
            request,
            backfill_attachment_embeddings(db_manager, attachment.id, embedding_service),
        )
    response.status_code = status.HTTP_201_CREATED
    return _to_knowledge_response(attachment)


@router.delete("/{attachment_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_knowledge_document(
    attachment_id: str,
    client_id: str = Depends(resolve_client_id),
    db: AsyncSession = Depends(get_db),
    file_processor: FileProcessor = Depends(get_file_processor),
) -> None:
    stmt = select(Attachment).where(
        Attachment.id == attachment_id,
        Attachment.client_id == client_id,
        Attachment.is_knowledge_base.is_(True),
    )
    attachment = (await db.execute(stmt)).scalar_one_or_none()
    if attachment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge Base document not found.",
        )

    storage_path = attachment.storage_path
    await delete_chunks_for_attachment(db, attachment.id)
    await db.delete(attachment)
    await db.commit()
    await file_processor.delete_file(storage_path)
