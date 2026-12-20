import io

import pytest
from PIL import Image


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(22, 22, 22)).save(buf, format="PNG")
    return buf.getvalue()


def _make_minimal_pdf_bytes(text: str = "Marianne Rapport 2026") -> bytes:
    stream_content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    parts: list[bytes] = [b"%PDF-1.4\n"]
    offsets: list[int] = [0]

    def add_obj(body: bytes) -> None:
        offsets.append(sum(len(p) for p in parts))
        parts.append(body)

    add_obj(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    add_obj(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
    add_obj(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
    )
    add_obj(
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )
    add_obj(
        b"5 0 obj\n<< /Length "
        + str(len(stream_content)).encode("ascii")
        + b" >>\nstream\n"
        + stream_content
        + b"\nendstream\nendobj\n"
    )

    xref_pos = sum(len(p) for p in parts)
    xref_lines = [f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n".encode("ascii"))
    parts.extend(xref_lines)
    parts.append(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return b"".join(parts)


@pytest.mark.asyncio
async def test_upload_valid_image_pdf_and_markdown(make_client) -> None:
    client, _ = await make_client()
    headers = {"X-Client-ID": "visitor-files-01"}

    async with client:
        png_res = await client.post(
            "/api/files/upload",
            files={"file": ("diagram.png", _make_png_bytes(), "image/png")},
            headers=headers,
        )
        assert png_res.status_code == 201
        png_body = png_res.json()
        assert png_body["mime_type"] == "image/png"
        assert png_body["is_image"] is True
        assert png_body["has_extracted_text"] is False

        pdf_res = await client.post(
            "/api/files/upload",
            files={"file": ("rapport.pdf", _make_minimal_pdf_bytes(), "application/pdf")},
            headers=headers,
        )
        assert pdf_res.status_code == 201
        pdf_body = pdf_res.json()
        assert pdf_body["mime_type"] == "application/pdf"
        assert pdf_body["is_image"] is False
        assert pdf_body["has_extracted_text"] is True

        md_res = await client.post(
            "/api/files/upload",
            files={"file": ("notes.md", b"# Titre\nContenu Markdown", "text/markdown")},
            headers=headers,
        )
        assert md_res.status_code == 201
        assert md_res.json()["mime_type"] == "text/markdown"
        assert md_res.json()["has_extracted_text"] is True


@pytest.mark.asyncio
async def test_upload_rejects_invalid_and_oversized_files(make_client) -> None:
    client, _ = await make_client(settings_overrides={"MAX_UPLOAD_MB": 1})
    headers = {"X-Client-ID": "visitor-files-02"}

    async with client:
        exe_res = await client.post(
            "/api/files/upload",
            files={"file": ("script.sh", b"#!/bin/sh\necho hi", "application/x-sh")},
            headers=headers,
        )
        assert exe_res.status_code == 400

        fake_png = await client.post(
            "/api/files/upload",
            files={"file": ("fake.png", b"not actually a png", "image/png")},
            headers=headers,
        )
        assert fake_png.status_code == 400

        fake_pdf = await client.post(
            "/api/files/upload",
            files={"file": ("fake.pdf", b"not a pdf header", "application/pdf")},
            headers=headers,
        )
        assert fake_pdf.status_code == 400

        binary_txt = await client.post(
            "/api/files/upload",
            files={"file": ("bad.txt", b"hello\x00world", "text/plain")},
            headers=headers,
        )
        assert binary_txt.status_code == 400

        oversized = await client.post(
            "/api/files/upload",
            files={"file": ("huge.txt", b"a" * (1024 * 1024 + 10), "text/plain")},
            headers=headers,
        )
        assert oversized.status_code == 413


@pytest.mark.asyncio
async def test_upload_image_with_generic_mime_and_reject_decompression_bomb(
    make_client, monkeypatch
) -> None:
    client, _ = await make_client()
    headers = {"X-Client-ID": "visitor-files-03"}

    async with client:
        generic_png = await client.post(
            "/api/files/upload",
            files={"file": ("diagram.png", _make_png_bytes(), "application/octet-stream")},
            headers=headers,
        )
        assert generic_png.status_code == 201
        assert generic_png.json()["mime_type"] == "image/png"
        assert generic_png.json()["is_image"] is True

        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 16)
        bomb_res = await client.post(
            "/api/files/upload",
            files={"file": ("bomb.png", _make_png_bytes(), "image/png")},
            headers=headers,
        )
        assert bomb_res.status_code == 400
