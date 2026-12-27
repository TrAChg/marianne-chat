import asyncio
import hashlib
import io
import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from fastapi import HTTPException, UploadFile, status
from PIL import Image, UnidentifiedImageError

IMAGE_MIME_TYPES: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
}

IMAGE_EXTENSIONS: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

PIL_FORMAT_TO_MIME: dict[str, str] = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
}

TEXT_EXTENSIONS: dict[str, str] = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
}

ALLOWED_MIME_TYPES: set[str] = {
    *IMAGE_MIME_TYPES.keys(),
    "application/pdf",
    "text/plain",
    "text/markdown",
}

MAX_EXTRACTED_TEXT_CHARS = 5_000_000
MAX_OUTLINE_ENTRIES = 250

_PAGE_MARKER_RE = re.compile(r"^\[Page\s+(\d+)\]$")
_CODE_FENCE_RE = re.compile(r"^(`{3,}|~{3,})(.*)$")
_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")
_PART_HEADING_RE = re.compile(r"^(?:Part|PART|Partie)\s+(?:[IVXLCDM]+|\d+)\b(?:\s*[:.\-–—]\s*.*)?$")
_CHAPTER_HEADING_RE = re.compile(
    r"^(?:Chapter|CHAPTER|Chapitre)\s+(?:[IVXLCDM]+|\d+)\b(?:\s*[:.\-–—]\s*.*)?$"
)


@dataclass(frozen=True)
class ProcessedFile:
    attachment_id: str
    filename: str
    mime_type: str
    size_bytes: int
    storage_path: str
    extracted_text: str | None
    outline_json: str | None = None


def sanitize_filename(raw_filename: str | None) -> str:
    name = Path(raw_filename or "document").name
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", "", name).strip()
    return cleaned[:200] or "document"


def _resolve_target_mime(declared_mime: str | None, filename: str) -> str:
    normalized = (declared_mime or "").split(";")[0].strip().lower()
    ext = Path(filename).suffix.lower()

    if normalized in IMAGE_MIME_TYPES:
        return normalized
    if ext in IMAGE_EXTENSIONS:
        return IMAGE_EXTENSIONS[ext]
    if normalized == "application/pdf" or ext == ".pdf":
        return "application/pdf"
    if ext in TEXT_EXTENSIONS:
        return TEXT_EXTENSIONS[ext]
    if normalized in ("text/plain", "text/markdown"):
        return normalized

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=("Unsupported file type. Allowed formats: PNG, JPEG, WEBP, PDF, TXT, and MD."),
    )


def _validate_image(data: bytes) -> tuple[str, str]:
    try:
        with Image.open(io.BytesIO(data)) as img:
            detected_format = (img.format or "").upper()
            img.verify()
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Image dimensions exceed the maximum allowed size.",
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or corrupted image file.",
        ) from exc

    detected_mime = PIL_FORMAT_TO_MIME.get(detected_format)
    if not detected_mime:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported image format. Allowed formats: PNG, JPEG, WEBP.",
        )

    return detected_mime, IMAGE_MIME_TYPES[detected_mime]


def _normalize_outline_entries(
    raw_entries: list[tuple[int, str, int]],
) -> str | None:
    cleaned: list[tuple[int, str, int]] = []
    for level, title, page in raw_entries:
        clean_title = re.sub(r"\s+", " ", title).strip()
        if not clean_title or level < 1 or page < 1:
            continue
        cleaned.append((int(level), clean_title[:200], int(page)))
    if not cleaned:
        return None
    if len(cleaned) > MAX_OUTLINE_ENTRIES:
        kept = sorted(
            range(len(cleaned)),
            key=lambda idx: (cleaned[idx][0], idx),
        )[:MAX_OUTLINE_ENTRIES]
        cleaned = [cleaned[idx] for idx in sorted(kept)]
    entries = [{"level": lvl, "title": ttl, "page": pg} for lvl, ttl, pg in cleaned]
    return json.dumps(entries, ensure_ascii=False)


def _update_code_fence(
    stripped: str,
    fence: tuple[str, int] | None,
) -> tuple[tuple[str, int] | None, bool]:
    match = _CODE_FENCE_RE.match(stripped)
    if fence is None:
        if match:
            marker, info = match.group(1), match.group(2)
            if marker[0] != "`" or "`" not in info:
                return (marker[0], len(marker)), True
        return None, False
    fence_char, fence_len = fence
    if (
        match
        and match.group(1)[0] == fence_char
        and len(match.group(1)) >= fence_len
        and not match.group(2).strip()
    ):
        return None, True
    return fence, True


def _match_text_heading(stripped: str, *, allow_markdown: bool) -> tuple[int, str] | None:
    if allow_markdown:
        md_match = _MD_HEADING_RE.match(stripped)
        if md_match:
            return len(md_match.group(1)), md_match.group(2)
    if len(stripped) <= 140:
        if _PART_HEADING_RE.match(stripped):
            return 1, stripped
        if _CHAPTER_HEADING_RE.match(stripped):
            return 2, stripped
    return None


def _extract_text_outline(
    text: str | None,
    *,
    allow_markdown: bool = True,
) -> str | None:
    if not text or not text.strip():
        return None
    raw_entries: list[tuple[int, str, int]] = []
    current_page = 1
    fence: tuple[str, int] | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if allow_markdown:
            fence, skip_line = _update_code_fence(stripped, fence)
            if skip_line:
                continue
        page_match = _PAGE_MARKER_RE.match(stripped)
        if page_match:
            current_page = max(1, int(page_match.group(1)))
            continue
        heading = _match_text_heading(stripped, allow_markdown=allow_markdown)
        if heading is not None:
            raw_entries.append((heading[0], heading[1], current_page))
    return _normalize_outline_entries(raw_entries)


def _extract_pdf_text_and_outline(data: bytes) -> tuple[str | None, str | None]:
    if not data.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid PDF file header.",
        )

    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            pages_text: list[str] = []
            for idx, page in enumerate(doc, start=1):
                text = (page.get_text("text") or "").strip()
                if text:
                    pages_text.append(f"[Page {idx}]\n{text}")
            toc_raw = doc.get_toc(simple=True)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to parse PDF file.",
        ) from exc

    extracted_text = "\n\n".join(pages_text)[:MAX_EXTRACTED_TEXT_CHARS] if pages_text else None
    toc_entries: list[tuple[int, str, int]] = [
        (int(item[0]), str(item[1]), int(item[2])) for item in toc_raw if len(item) >= 3
    ]
    outline_json = _normalize_outline_entries(toc_entries) or _extract_text_outline(
        extracted_text, allow_markdown=False
    )
    return extracted_text, outline_json


def _validate_and_extract_text(data: bytes) -> str:
    if b"\x00" in data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Binary content is not allowed for text documents.",
        )
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text file must be valid UTF-8.",
        ) from exc

    return decoded[:MAX_EXTRACTED_TEXT_CHARS]


def _write_upload_bytes(target_dir: Path, storage_path: Path, data: bytes) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    storage_path.write_bytes(data)


def _file_exists_sync(storage_path: str) -> bool:
    return Path(storage_path).is_file()


def _read_file_bytes(storage_path: str) -> bytes | None:
    path = Path(storage_path)
    if not path.is_file():
        return None
    return path.read_bytes()


def _delete_file_sync(storage_path: str) -> None:
    path = Path(storage_path)
    if path.is_file():
        path.unlink(missing_ok=True)


class FileProcessor:
    def __init__(self, upload_dir: str, max_upload_bytes: int) -> None:
        self.upload_dir = Path(upload_dir)
        self.max_upload_bytes = max_upload_bytes

    async def process_upload(
        self,
        upload: UploadFile,
        client_id: str,
        *,
        allow_images: bool = True,
    ) -> ProcessedFile:
        filename = sanitize_filename(upload.filename)
        data = await upload.read(self.max_upload_bytes + 1)

        if not data:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )

        if len(data) > self.max_upload_bytes:
            max_mb = max(1, self.max_upload_bytes // (1024 * 1024))
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"File exceeds the maximum allowed size of {max_mb} MB.",
            )

        target_mime = _resolve_target_mime(upload.content_type, filename)
        if not allow_images and target_mime in IMAGE_MIME_TYPES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Knowledge Base only accepts PDF, TXT, and MD documents.",
            )

        extracted_text: str | None = None
        outline_json: str | None = None

        if target_mime in IMAGE_MIME_TYPES:
            canonical_mime, ext = await asyncio.to_thread(_validate_image, data)
        elif target_mime == "application/pdf":
            canonical_mime = "application/pdf"
            ext = ".pdf"
            extracted_text, outline_json = await asyncio.to_thread(
                _extract_pdf_text_and_outline, data
            )
        else:
            canonical_mime = target_mime
            ext = ".md" if target_mime == "text/markdown" else ".txt"
            extracted_text = await asyncio.to_thread(_validate_and_extract_text, data)
            outline_json = await asyncio.to_thread(
                _extract_text_outline,
                extracted_text,
                allow_markdown=canonical_mime == "text/markdown",
            )

        return await self._store_bytes(
            client_id=client_id,
            filename=filename,
            canonical_mime=canonical_mime,
            ext=ext,
            data=data,
            extracted_text=extracted_text,
            outline_json=outline_json,
        )

    async def save_text_document(
        self,
        *,
        client_id: str,
        filename: str,
        content: str,
        mime_type: str = "text/markdown",
    ) -> ProcessedFile:
        safe_name = sanitize_filename(filename)
        data = content.encode("utf-8")
        ext = ".md" if mime_type == "text/markdown" else ".txt"
        capped_text = content[:MAX_EXTRACTED_TEXT_CHARS]
        outline_json = await asyncio.to_thread(
            _extract_text_outline,
            capped_text,
            allow_markdown=mime_type == "text/markdown",
        )
        return await self._store_bytes(
            client_id=client_id,
            filename=safe_name,
            canonical_mime=mime_type,
            ext=ext,
            data=data,
            extracted_text=capped_text,
            outline_json=outline_json,
        )

    async def _store_bytes(
        self,
        *,
        client_id: str,
        filename: str,
        canonical_mime: str,
        ext: str,
        data: bytes,
        extracted_text: str | None,
        outline_json: str | None = None,
    ) -> ProcessedFile:
        attachment_id = str(uuid.uuid4())
        client_dir_name = hashlib.sha256(client_id.encode("utf-8")).hexdigest()[:24]
        target_dir = self.upload_dir / client_dir_name
        storage_path = target_dir / f"{attachment_id}{ext}"
        await asyncio.to_thread(_write_upload_bytes, target_dir, storage_path, data)

        return ProcessedFile(
            attachment_id=attachment_id,
            filename=filename,
            mime_type=canonical_mime,
            size_bytes=len(data),
            storage_path=str(storage_path),
            extracted_text=extracted_text,
            outline_json=outline_json,
        )

    @staticmethod
    async def file_exists(storage_path: str) -> bool:
        return await asyncio.to_thread(_file_exists_sync, storage_path)

    @staticmethod
    async def read_bytes(storage_path: str) -> bytes | None:
        return await asyncio.to_thread(_read_file_bytes, storage_path)

    @staticmethod
    async def delete_file(storage_path: str) -> None:
        await asyncio.to_thread(_delete_file_sync, storage_path)
