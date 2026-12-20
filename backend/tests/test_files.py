import io
from pathlib import Path

import pytest
from PIL import Image
from sqlalchemy import select

from app.api.routes.files import _build_inline_content_disposition
from app.core.session import CLIENT_ID_COOKIE
from app.db.models import Attachment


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


@pytest.mark.asyncio
async def test_owner_can_fetch_png_pdf_and_txt_content_with_security_headers(make_client) -> None:
    client, _ = await make_client()
    headers = {"X-Client-ID": "visitor-owner-01"}
    png_bytes = _make_png_bytes()
    pdf_bytes = _make_minimal_pdf_bytes("Rapport Annuel 2026")
    txt_bytes = b"Bonjour Marianne\nLigne 2"

    async with client:
        png_id = (
            await client.post(
                "/api/files/upload",
                files={"file": ("diagram.png", png_bytes, "image/png")},
                headers=headers,
            )
        ).json()["id"]
        pdf_id = (
            await client.post(
                "/api/files/upload",
                files={"file": ("Résumé été.pdf", pdf_bytes, "application/pdf")},
                headers=headers,
            )
        ).json()["id"]
        txt_id = (
            await client.post(
                "/api/files/upload",
                files={"file": ("notes.txt", txt_bytes, "text/plain")},
                headers=headers,
            )
        ).json()["id"]

        png_res = await client.get(f"/api/files/{png_id}/content", headers=headers)
        assert png_res.status_code == 200
        assert png_res.content == png_bytes
        assert png_res.headers["content-type"] == "image/png"
        assert png_res.headers["x-content-type-options"] == "nosniff"
        assert png_res.headers["x-frame-options"] == "DENY"
        assert "private" in png_res.headers["cache-control"]
        assert {v.strip() for v in png_res.headers["vary"].split(",")} >= {
            "X-Client-ID",
            "Cookie",
        }
        assert png_res.headers["content-disposition"] == 'inline; filename="diagram.png"'

        cors_png_res = await client.get(
            f"/api/files/{png_id}/content",
            headers={**headers, "Origin": "http://localhost:5173"},
        )
        assert cors_png_res.status_code == 200
        assert {v.strip() for v in cors_png_res.headers["vary"].split(",")} >= {
            "X-Client-ID",
            "Cookie",
            "Origin",
        }

        pdf_res = await client.get(f"/api/files/{pdf_id}/content", headers=headers)
        assert pdf_res.status_code == 200
        assert pdf_res.content == pdf_bytes
        assert pdf_res.headers["content-type"] == "application/pdf"
        assert pdf_res.headers["x-content-type-options"] == "nosniff"
        assert "private" in pdf_res.headers["cache-control"]
        assert {v.strip() for v in pdf_res.headers["vary"].split(",")} >= {
            "X-Client-ID",
            "Cookie",
        }
        pdf_cd = pdf_res.headers["content-disposition"]
        assert pdf_cd.startswith('inline; filename="Resume ete.pdf"')
        assert "filename*=UTF-8''R%C3%A9sum%C3%A9%20%C3%A9t%C3%A9.pdf" in pdf_cd
        assert "\r" not in pdf_cd and "\n" not in pdf_cd

        txt_res = await client.get(f"/api/files/{txt_id}/content", headers=headers)
        assert txt_res.status_code == 200
        assert txt_res.content == txt_bytes
        assert txt_res.headers["content-type"].startswith("text/plain")
        assert txt_res.headers["x-content-type-options"] == "nosniff"
        assert "private" in txt_res.headers["cache-control"]
        assert {v.strip() for v in txt_res.headers["vary"].split(",")} >= {
            "X-Client-ID",
            "Cookie",
        }
        assert txt_res.headers["content-disposition"] == 'inline; filename="notes.txt"'

        text_meta = await client.get(f"/api/files/{pdf_id}/text", headers=headers)
        assert text_meta.status_code == 200
        assert {v.strip() for v in text_meta.headers["vary"].split(",")} >= {
            "X-Client-ID",
            "Cookie",
        }
        body = text_meta.json()
        assert body["id"] == pdf_id
        assert body["mime_type"] == "application/pdf"
        assert "Rapport Annuel 2026" in (body["extracted_text"] or "")
        assert body["available_on_disk"] is True


@pytest.mark.asyncio
async def test_other_session_cookie_gets_404_on_content_and_text(make_client) -> None:
    client, _ = await make_client()
    owner_cookie = {CLIENT_ID_COOKIE: "session-owner-cookie-01"}
    intruder_cookie = {CLIENT_ID_COOKIE: "session-intruder-cookie-02"}

    async with client:
        upload = await client.post(
            "/api/files/upload",
            files={"file": ("secret.txt", b"Confidentiel", "text/plain")},
            cookies=owner_cookie,
        )
        assert upload.status_code == 201
        att_id = upload.json()["id"]

        owner_get = await client.get(f"/api/files/{att_id}/content", cookies=owner_cookie)
        assert owner_get.status_code == 200

        client.cookies.clear()
        intruder_content = await client.get(
            f"/api/files/{att_id}/content",
            cookies=intruder_cookie,
        )
        assert intruder_content.status_code == 404

        intruder_text = await client.get(
            f"/api/files/{att_id}/text",
            cookies=intruder_cookie,
        )
        assert intruder_text.status_code == 404

        missing_content = await client.get(
            "/api/files/nonexistent-id/content",
            cookies=owner_cookie,
        )
        assert missing_content.status_code == 404


@pytest.mark.asyncio
async def test_missing_file_on_disk_returns_404_content_and_text_fallback(
    make_client, tmp_path: Path
) -> None:
    client, _ = await make_client()
    headers = {"X-Client-ID": "visitor-ephemeral-01"}

    async with client:
        upload = await client.post(
            "/api/files/upload",
            files={
                "file": (
                    "rapport-ephemere.pdf",
                    _make_minimal_pdf_bytes("Texte extrait sauvegarde"),
                    "application/pdf",
                )
            },
            headers=headers,
        )
        assert upload.status_code == 201
        att_id = upload.json()["id"]

        stored_files = list((tmp_path / "uploads").rglob(f"{att_id}.*"))
        assert len(stored_files) == 1
        stored_files[0].unlink()

        content_res = await client.get(f"/api/files/{att_id}/content", headers=headers)
        assert content_res.status_code == 404
        assert content_res.json()["detail"] == "Attachment file is no longer available on disk."

        text_res = await client.get(f"/api/files/{att_id}/text", headers=headers)
        assert text_res.status_code == 200
        text_body = text_res.json()
        assert text_body["id"] == att_id
        assert text_body["filename"] == "rapport-ephemere.pdf"
        assert text_body["mime_type"] == "application/pdf"
        assert "Texte extrait sauvegarde" in (text_body["extracted_text"] or "")
        assert text_body["available_on_disk"] is False


@pytest.mark.asyncio
async def test_content_endpoint_blocks_disallowed_mime_types(make_client) -> None:
    client, _ = await make_client()
    headers = {"X-Client-ID": "visitor-mime-guard-01"}

    async with client:
        upload = await client.post(
            "/api/files/upload",
            files={"file": ("note.txt", b"<svg onload=alert(1)></svg>", "text/plain")},
            headers=headers,
        )
        assert upload.status_code == 201
        att_id = upload.json()["id"]

        db_manager = client._transport.app.state.db_manager  # type: ignore[attr-defined]
        async with db_manager.session_factory() as session:
            att = (
                await session.execute(select(Attachment).where(Attachment.id == att_id))
            ).scalar_one()
            att.mime_type = "image/svg+xml"
            await session.commit()

        blocked = await client.get(f"/api/files/{att_id}/content", headers=headers)
        assert blocked.status_code == 415


def test_inline_content_disposition_strips_quotes_and_newlines() -> None:
    header = _build_inline_content_disposition('bad"name\r\nSet-Cookie: x=1;été.pdf')
    assert "\r" not in header
    assert "\n" not in header
    assert header.startswith('inline; filename="bad_nameSet-Cookie: x=1_ete.pdf"')
    assert "filename*=UTF-8''" in header
