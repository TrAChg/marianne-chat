import asyncio
import io
import logging
import re
from dataclasses import dataclass, replace
from typing import Any

import pymupdf
from PIL import Image
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Attachment
from app.services.file_processor import FileProcessor
from app.services.llm_client import ChatAttachment, ChatMessage
from app.services.rag_context import RetrievedSource, normalize_search_text

logger = logging.getLogger(__name__)

MAX_VISUAL_PAGE_BYTES = 350_000
MIN_DRAWINGS_FOR_VISUAL = 15
_VISUAL_TERMS = (
    "image",
    "figure",
    "diagram",
    "schema",
    "graph",
    "chart",
    "graphique",
    "tableau",
    "table",
    "hinh",
    "anh",
    "bieu do",
    "so do",
    "screenshot",
    "illustration",
    "code",
)
_VISUAL_QUERY_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(term) for term in _VISUAL_TERMS) + r")s?\b"
)


@dataclass(frozen=True)
class VisualPageRef:
    attachment_id: str
    filename: str
    page_number: int
    reason: str

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "attachment_id": self.attachment_id,
            "filename": self.filename,
            "page_number": self.page_number,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class VisualPageImage:
    ref: VisualPageRef
    mime_type: str
    data: bytes


def is_visual_query(query: str) -> bool:
    if not query.strip():
        return False
    return bool(_VISUAL_QUERY_RE.search(normalize_search_text(query)))


def _encode_pixmap_jpeg(pix: pymupdf.Pixmap) -> bytes:
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    for _ in range(4):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=75, optimize=True)
        data = buf.getvalue()
        if len(data) <= MAX_VISUAL_PAGE_BYTES:
            return data
        next_w = max(1, int(img.width * 0.75))
        next_h = max(1, int(img.height * 0.75))
        if (next_w, next_h) == img.size:
            return data
        img = img.resize((next_w, next_h), Image.Resampling.LANCZOS)
    return data


def _render_candidate_pages_sync(
    raw_pdf: bytes,
    attachment_id: str,
    filename: str,
    page_numbers: list[int],
    *,
    visual_requested: bool,
    remaining_slots: int,
) -> list[VisualPageImage]:
    if remaining_slots <= 0 or not raw_pdf:
        return []
    rendered: list[VisualPageImage] = []
    try:
        with pymupdf.open(stream=raw_pdf, filetype="pdf") as doc:
            for page_number in page_numbers:
                if len(rendered) >= remaining_slots:
                    break
                page_idx = page_number - 1
                if page_idx < 0 or page_idx >= len(doc):
                    continue
                page = doc[page_idx]
                has_visuals = (
                    len(page.get_images()) > 0
                    or len(page.get_drawings()) >= MIN_DRAWINGS_FOR_VISUAL
                )
                if not has_visuals and not visual_requested:
                    continue
                pix = page.get_pixmap(dpi=120, alpha=False)
                jpeg_bytes = _encode_pixmap_jpeg(pix)
                reason = "has_visuals" if has_visuals else "visual_query"
                rendered.append(
                    VisualPageImage(
                        ref=VisualPageRef(
                            attachment_id=attachment_id,
                            filename=filename,
                            page_number=page_number,
                            reason=reason,
                        ),
                        mime_type="image/jpeg",
                        data=jpeg_bytes,
                    )
                )
    except Exception as exc:
        logger.warning("Skipping visual grounding for %s: %s", filename, exc)
    return rendered


def _collect_candidate_pages(sources: list[RetrievedSource]) -> list[tuple[str, int]]:
    ranked = sorted(sources, key=lambda s: (-s.score, s.index))
    seen: set[tuple[str, int]] = set()
    candidates: list[tuple[str, int]] = []
    for source in ranked:
        if source.page_number is None or source.page_number < 1:
            continue
        key = (source.attachment_id, source.page_number)
        if key not in seen:
            seen.add(key)
            candidates.append(key)
    return candidates


async def select_and_render_visual_pages(
    db: AsyncSession,
    file_processor: FileProcessor,
    *,
    client_id: str,
    sources: list[RetrievedSource],
    query: str,
    max_pages: int = 2,
) -> list[VisualPageImage]:
    if max_pages <= 0 or not sources:
        return []
    candidates = _collect_candidate_pages(sources)
    if not candidates:
        return []

    att_ids = list(dict.fromkeys(att_id for att_id, _ in candidates))
    stmt = select(Attachment).where(
        Attachment.id.in_(att_ids),
        Attachment.client_id == client_id,
        Attachment.mime_type == "application/pdf",
    )
    pdf_by_id = {att.id: att for att in (await db.execute(stmt)).scalars()}
    if not pdf_by_id:
        return []

    pages_by_att: dict[str, list[int]] = {}
    ordered_att_ids: list[str] = []
    for att_id, page_num in candidates:
        if att_id not in pdf_by_id:
            continue
        if att_id not in pages_by_att:
            ordered_att_ids.append(att_id)
            pages_by_att[att_id] = []
        pages_by_att[att_id].append(page_num)

    visual_requested = is_visual_query(query)
    results: list[VisualPageImage] = []
    for att_id in ordered_att_ids:
        if len(results) >= max_pages:
            break
        att = pdf_by_id[att_id]
        raw_pdf = await file_processor.read_bytes(att.storage_path)
        if not raw_pdf:
            continue
        rendered = await asyncio.to_thread(
            _render_candidate_pages_sync,
            raw_pdf,
            att.id,
            att.filename,
            pages_by_att[att_id],
            visual_requested=visual_requested,
            remaining_slots=max_pages - len(results),
        )
        results.extend(rendered)
    return results


async def prepare_visual_grounding(
    db: AsyncSession,
    file_processor: FileProcessor,
    chat_history: list[ChatMessage],
    *,
    client_id: str,
    sources: list[RetrievedSource],
    query: str,
    max_pages: int = 2,
) -> tuple[list[ChatMessage], list[VisualPageRef]]:
    images = await select_and_render_visual_pages(
        db,
        file_processor,
        client_id=client_id,
        sources=sources,
        query=query,
        max_pages=max_pages,
    )
    if not images or not chat_history:
        return chat_history, []

    last_user_idx = next(
        (idx for idx in range(len(chat_history) - 1, -1, -1) if chat_history[idx].role == "user"),
        None,
    )
    if last_user_idx is None:
        return chat_history, []

    visual_attachments = [
        ChatAttachment(
            filename=f"{img.ref.filename} (p. {img.ref.page_number})",
            mime_type=img.mime_type,
            data=img.data,
            is_visual_page=True,
        )
        for img in images
    ]
    updated = list(chat_history)
    target = updated[last_user_idx]
    updated[last_user_idx] = replace(
        target,
        attachments=[*target.attachments, *visual_attachments],
    )
    return updated, [img.ref for img in images]
