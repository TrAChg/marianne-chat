import asyncio
import hashlib
import io
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import HTTPException, UploadFile, status
from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader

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


@dataclass(frozen=True)
class ProcessedFile:
    attachment_id: str
    filename: str
    mime_type: str
    size_bytes: int
    storage_path: str
    extracted_text: str | None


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


def _validate_and_extract_pdf(data: bytes) -> str | None:
    if not data.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid PDF file header.",
        )

    try:
        reader = PdfReader(io.BytesIO(data))
        pages_text: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages_text.append(f"[Page {idx}]\n{text}")
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to parse PDF file.",
        ) from exc

    if not pages_text:
        return None
    joined = "\n\n".join(pages_text)
    return joined[:MAX_EXTRACTED_TEXT_CHARS]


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

        if target_mime in IMAGE_MIME_TYPES:
            canonical_mime, ext = await asyncio.to_thread(_validate_image, data)
        elif target_mime == "application/pdf":
            canonical_mime = "application/pdf"
            ext = ".pdf"
            extracted_text = await asyncio.to_thread(_validate_and_extract_pdf, data)
        else:
            canonical_mime = target_mime
            ext = ".md" if target_mime == "text/markdown" else ".txt"
            extracted_text = await asyncio.to_thread(_validate_and_extract_text, data)

        return await self._store_bytes(
            client_id=client_id,
            filename=filename,
            canonical_mime=canonical_mime,
            ext=ext,
            data=data,
            extracted_text=extracted_text,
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
        return await self._store_bytes(
            client_id=client_id,
            filename=safe_name,
            canonical_mime=mime_type,
            ext=ext,
            data=data,
            extracted_text=content[:MAX_EXTRACTED_TEXT_CHARS],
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
