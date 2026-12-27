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
MAX_VISUAL_PAGE_DIM = 1600
VISUAL_RENDER_DPI = 120
MIN_DRAWINGS_FOR_VISUAL = 15
_RETRIEVAL_TIER: dict[str, int] = {
    "hybrid": 0,
    "dense": 0,
    "bm25": 0,
    "global_overview": 0,
    "neighbor": 1,
    "graph_bridge": 2,
}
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


def _render_page_pixmap(page: pymupdf.Page) -> pymupdf.Pixmap | None:
    rect = page.rect
    if rect.width <= 0 or rect.height <= 0:
        return None
    max_side = max(rect.width, rect.height, 1.0)
    scale = min(VISUAL_RENDER_DPI / 72.0, MAX_VISUAL_PAGE_DIM / max_side)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    if pix.width <= 0 or pix.height <= 0:
        return None
    return pix


def _render_candidate_pages_sync(
    raw_pdf: bytes,
    attachment_id: str,
    filename: str,
    ranked_pages: list[tuple[int, int]],
    *,
    visual_requested: bool,
    remaining_slots: int,
) -> list[tuple[int, VisualPageImage]]:
    if remaining_slots <= 0 or not raw_pdf:
        return []
    rendered: list[tuple[int, VisualPageImage]] = []
    try:
        with pymupdf.open(stream=raw_pdf, filetype="pdf") as doc:
            for rank, page_number in ranked_pages:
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
                pix = _render_page_pixmap(page)
                if pix is None:
                    continue
                jpeg_bytes = _encode_pixmap_jpeg(pix)
                reason = "has_visuals" if has_visuals else "visual_query"
                rendered.append(
                    (
                        rank,
                        VisualPageImage(
                            ref=VisualPageRef(
                                attachment_id=attachment_id,
                                filename=filename,
                                page_number=page_number,
                                reason=reason,
                            ),
                            mime_type="image/jpeg",
                            data=jpeg_bytes,
                        ),
                    )
                )
    except Exception as exc:
        logger.warning("Skipping visual grounding for %s: %s", filename, exc)
    return rendered


def _collect_candidate_pages(sources: list[RetrievedSource]) -> list[tuple[str, int]]:
    ranked = sorted(
        sources,
        key=lambda s: (_RETRIEVAL_TIER.get(s.retrieval_mode, 1), -s.score, s.index),
    )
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


def _group_pdf_candidates(
    candidates: list[tuple[str, int]],
    pdf_by_id: dict[str, Attachment],
) -> tuple[list[str], dict[str, list[tuple[int, int]]]]:
    pages_by_att: dict[str, list[tuple[int, int]]] = {}
    ordered_att_ids: list[str] = []
    for rank, (att_id, page_num) in enumerate(candidates):
        if att_id not in pdf_by_id:
            continue
        if att_id not in pages_by_att:
            ordered_att_ids.append(att_id)
            pages_by_att[att_id] = []
        pages_by_att[att_id].append((rank, page_num))
    return ordered_att_ids, pages_by_att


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

    ordered_att_ids, pages_by_att = _group_pdf_candidates(candidates, pdf_by_id)
    visual_requested = is_visual_query(query)
    selected: list[tuple[int, VisualPageImage]] = []
    for att_id in ordered_att_ids:
        att_pages = pages_by_att[att_id]
        cutoff = selected[max_pages - 1][0] if len(selected) >= max_pages else None
        if cutoff is not None and att_pages[0][0] >= cutoff:
            break
        eligible = [item for item in att_pages if cutoff is None or item[0] < cutoff]
        locked_better = sum(1 for rank, _ in selected if rank < eligible[0][0])
        raw_pdf = await file_processor.read_bytes(pdf_by_id[att_id].storage_path)
        if not raw_pdf:
            continue
        rendered = await asyncio.to_thread(
            _render_candidate_pages_sync,
            raw_pdf,
            att_id,
            pdf_by_id[att_id].filename,
            eligible,
            visual_requested=visual_requested,
            remaining_slots=max_pages - locked_better,
        )
        if rendered:
            selected.extend(rendered)
            selected.sort(key=lambda item: item[0])
            selected = selected[:max_pages]
    return [img for _, img in selected]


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
