import asyncio

import anyio
import pytest
from google.genai import errors as genai_errors
from sqlalchemy import text

from app.services.chat_stream import AssistantStreamContext, stream_assistant_response
from app.services.llm_client import ChatMessage
from tests.conftest import FakeChunk, parse_sse_events
from tests.test_files import _make_minimal_pdf_bytes, _make_png_bytes


@pytest.mark.asyncio
async def test_sse_streaming_auto_title_edit_and_regenerate(make_client) -> None:
    call_count = 0

    async def handler(model, _contents, config):
        nonlocal call_count
        call_count += 1
        sys_prompt = config.system_instruction if config else None
        if sys_prompt and "3 to 6 word title" in sys_prompt:
            yield FakeChunk("Synthèse sur FastAPI")
            return
        if call_count == 1:
            yield FakeChunk("Bonjour ")
            yield FakeChunk("depuis Marianne Chat.")
        else:
            yield FakeChunk("Réponse révisée ")
            yield FakeChunk(f"via {model}.")

    client, fake_genai = await make_client(stream_handler=handler)
    headers = {"X-Client-ID": "visitor-stream-01"}

    async with client:
        conv_id = (await client.post("/api/conversations", headers=headers)).json()["id"]

        res = await client.post(
            f"/api/conversations/{conv_id}/messages/stream",
            json={"content": "Présente FastAPI en deux phrases."},
            headers=headers,
        )
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("text/event-stream")

        events = parse_sse_events(res.text)
        event_names = [name for name, _ in events]
        assert "meta" in event_names
        assert "token" in event_names
        assert "title" in event_names
        assert event_names[-1] == "done"

        meta_payload = next(payload for name, payload in events if name == "meta")
        assert meta_payload["model_used"] == "gemini-3.5-flash-lite"
        assert meta_payload["fallback_from"] is None
        user_msg_id = meta_payload["user_message_id"]
        assistant_msg_id = meta_payload["assistant_message_id"]

        tokens = "".join(payload["text"] for name, payload in events if name == "token")
        assert tokens == "Bonjour depuis Marianne Chat."

        title_payload = next(payload for name, payload in events if name == "title")
        assert title_payload["title"] == "Synthèse sur FastAPI"

        detail = (await client.get(f"/api/conversations/{conv_id}", headers=headers)).json()
        assert detail["title"] == "Synthèse sur FastAPI"
        assert len(detail["messages"]) == 2
        assert detail["messages"][0]["id"] == user_msg_id
        assert detail["messages"][1]["id"] == assistant_msg_id

        regen_res = await client.post(
            f"/api/conversations/{conv_id}/messages/{assistant_msg_id}/regenerate",
            json={"model_id": "gemini-3.1-flash-lite"},
            headers=headers,
        )
        assert regen_res.status_code == 200
        regen_events = parse_sse_events(regen_res.text)
        regen_tokens = "".join(p["text"] for n, p in regen_events if n == "token")
        assert regen_tokens == "Réponse révisée via gemini-3.1-flash-lite."

        detail_after_regen = (
            await client.get(f"/api/conversations/{conv_id}", headers=headers)
        ).json()
        assert len(detail_after_regen["messages"]) == 2
        assert detail_after_regen["messages"][1]["content"] == regen_tokens

        edit_res = await client.post(
            f"/api/conversations/{conv_id}/messages/stream",
            json={
                "content": "Question modifiée sur FastAPI",
                "replace_message_id": user_msg_id,
            },
            headers=headers,
        )
        assert edit_res.status_code == 200
        detail_after_edit = (
            await client.get(f"/api/conversations/{conv_id}", headers=headers)
        ).json()
        assert len(detail_after_edit["messages"]) == 2
        assert detail_after_edit["messages"][0]["content"] == "Question modifiée sur FastAPI"
        assert fake_genai is not None and len(fake_genai.models_api.calls) >= 4


@pytest.mark.asyncio
async def test_automatic_fallback_on_429_and_timeout_to_gemma_with_pdf_text(make_client) -> None:
    attempted_models: list[str] = []

    async def handler(model, contents, config):
        sys_prompt = config.system_instruction if config else None
        if sys_prompt and "3 to 6 word title" in sys_prompt:
            yield FakeChunk("Analyse PDF")
            return

        attempted_models.append(model)
        if model == "gemini-3.8-flash":
            raise genai_errors.APIError(429, {"error": {"message": "Quota exceeded"}})
        if model == "gemini-3.5-flash-lite":
            await asyncio.sleep(5.0)
            yield FakeChunk("Too slow")
        if model == "gemini-3.1-flash-lite":
            raise genai_errors.APIError(503, {"error": {"message": "Service unavailable"}})
        if model == "gemma-4-31b-it":
            assert config is None
            joined_parts = " ".join(
                part.text for msg in contents for part in msg.parts if getattr(part, "text", None)
            )
            assert "Marianne Rapport 2026" in joined_parts
            yield FakeChunk("Analyse réussie sur Gemma 4 31B.")

    client, _ = await make_client(
        stream_handler=handler,
        settings_overrides={"LLM_FIRST_TOKEN_TIMEOUT_SECONDS": 0.15},
    )
    headers = {"X-Client-ID": "visitor-fallback-01"}

    async with client:
        upload = await client.post(
            "/api/files/upload",
            files={
                "file": (
                    "rapport.pdf",
                    _make_minimal_pdf_bytes("Marianne Rapport 2026"),
                    "application/pdf",
                )
            },
            headers=headers,
        )
        assert upload.status_code == 201
        att_id = upload.json()["id"]

        conv_id = (
            await client.post(
                "/api/conversations",
                json={"model_id": "gemini-3.8-flash", "persona_id": "documents"},
                headers=headers,
            )
        ).json()["id"]

        res = await client.post(
            f"/api/conversations/{conv_id}/messages/stream",
            json={"content": "Résume ce document", "attachment_ids": [att_id]},
            headers=headers,
        )
        assert res.status_code == 200
        events = parse_sse_events(res.text)

        meta = next(p for n, p in events if n == "meta")
        assert meta["model_used"] == "gemma-4-31b-it"
        assert meta["fallback_from"] == "gemini-3.8-flash"
        assert attempted_models == [
            "gemini-3.8-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemma-4-31b-it",
        ]

        tokens = "".join(p["text"] for n, p in events if n == "token")
        assert tokens == "Analyse réussie sur Gemma 4 31B."


@pytest.mark.asyncio
async def test_all_models_rate_limited_emits_sse_error(make_client) -> None:
    async def handler(_model, _contents, _config):
        raise genai_errors.APIError(429, {"error": {"message": "Quota exhausted"}})
        yield FakeChunk("unreachable")

    client, _ = await make_client(stream_handler=handler)
    headers = {"X-Client-ID": "visitor-exhausted-1"}

    async with client:
        conv_id = (await client.post("/api/conversations", headers=headers)).json()["id"]
        res = await client.post(
            f"/api/conversations/{conv_id}/messages/stream",
            json={"content": "Bonjour"},
            headers=headers,
        )
        assert res.status_code == 200
        events = parse_sse_events(res.text)
        assert events[-1][0] == "error"
        assert events[-1][1]["code"] == "all_models_unavailable"


@pytest.mark.asyncio
async def test_multimodal_image_sent_as_inline_bytes_to_gemini(make_client) -> None:
    saw_image_blob = False

    async def handler(_model, contents, config):
        nonlocal saw_image_blob
        sys_prompt = config.system_instruction if config else None
        if sys_prompt and "3 to 6 word title" in sys_prompt:
            yield FakeChunk("Analyse d'image")
            return
        for msg in contents:
            for part in msg.parts:
                inline_data = getattr(part, "inline_data", None)
                if inline_data and inline_data.mime_type == "image/png" and inline_data.data:
                    saw_image_blob = True
        yield FakeChunk("Image bien reçue.")

    client, _ = await make_client(stream_handler=handler)
    headers = {"X-Client-ID": "visitor-vision-01"}

    async with client:
        upload = await client.post(
            "/api/files/upload",
            files={"file": ("schema.png", _make_png_bytes(), "image/png")},
            headers=headers,
        )
        assert upload.status_code == 201
        att_id = upload.json()["id"]

        conv_id = (await client.post("/api/conversations", headers=headers)).json()["id"]
        res = await client.post(
            f"/api/conversations/{conv_id}/messages/stream",
            json={"content": "Décris cette image", "attachment_ids": [att_id]},
            headers=headers,
        )
        assert res.status_code == 200
        assert saw_image_blob is True


@pytest.mark.asyncio
async def test_partial_stream_persisted_on_cancel_generatorexit_and_deleted_conv(
    make_client,
) -> None:
    async def handler(_model, _contents, _config):
        yield FakeChunk("Début ")
        yield FakeChunk("interrompu")
        await asyncio.sleep(10.0)
        yield FakeChunk(" jamais atteint")

    client, _ = await make_client(stream_handler=handler)
    app = client._transport.app
    db_manager = app.state.db_manager
    llm_service = app.state.llm_service
    headers = {"X-Client-ID": "visitor-cancel-01"}

    async with client:
        conv1 = (await client.post("/api/conversations", headers=headers)).json()["id"]
        gen1 = stream_assistant_response(
            AssistantStreamContext(
                db_manager=db_manager,
                llm_service=llm_service,
                conversation_id=conv1,
                user_message_id="u-cancel",
                chat_history=[ChatMessage(role="user", content="Bonjour")],
                system_prompt="Help",
                requested_model="auto",
                should_auto_title=False,
                first_user_prompt="Bonjour",
            )
        )
        with anyio.CancelScope() as scope:
            seen_tokens = 0
            async for chunk in gen1:
                if chunk.startswith("event: token"):
                    seen_tokens += 1
                    if seen_tokens == 2:
                        scope.cancel()
        await gen1.aclose()

        detail1 = (await client.get(f"/api/conversations/{conv1}", headers=headers)).json()
        assert len(detail1["messages"]) == 1
        assert detail1["messages"][0]["content"] == "Début interrompu"

        conv2 = (await client.post("/api/conversations", headers=headers)).json()["id"]
        gen2 = stream_assistant_response(
            AssistantStreamContext(
                db_manager=db_manager,
                llm_service=llm_service,
                conversation_id=conv2,
                user_message_id="u-genexit",
                chat_history=[ChatMessage(role="user", content="Bonjour")],
                system_prompt="Help",
                requested_model="auto",
                should_auto_title=False,
                first_user_prompt="Bonjour",
            )
        )
        first_meta = await anext(gen2)
        assert first_meta.startswith("event: meta")
        first_tok = await anext(gen2)
        assert first_tok.startswith("event: token")
        await gen2.aclose()

        detail2 = (await client.get(f"/api/conversations/{conv2}", headers=headers)).json()
        assert len(detail2["messages"]) == 1
        assert detail2["messages"][0]["content"] == "Début "

        conv3 = (await client.post("/api/conversations", headers=headers)).json()["id"]
        gen3 = stream_assistant_response(
            AssistantStreamContext(
                db_manager=db_manager,
                llm_service=llm_service,
                conversation_id=conv3,
                user_message_id="u-deleted",
                chat_history=[ChatMessage(role="user", content="Bonjour")],
                system_prompt="Help",
                requested_model="auto",
                should_auto_title=False,
                first_user_prompt="Bonjour",
            )
        )
        await anext(gen3)
        await anext(gen3)
        del_res = await client.delete(f"/api/conversations/{conv3}", headers=headers)
        assert del_res.status_code == 204
        await gen3.aclose()


@pytest.mark.asyncio
async def test_attachment_relink_rejected_while_edit_reattach_and_dedup_succeed(
    make_client,
) -> None:
    async def handler(_model, _contents, config):
        sys_prompt = config.system_instruction if config else None
        if sys_prompt and "3 to 6 word title" in sys_prompt:
            yield FakeChunk("Docs")
            return
        yield FakeChunk("Reçu")

    client, _ = await make_client(stream_handler=handler)
    headers = {"X-Client-ID": "visitor-attach-01"}

    async with client:
        upload = await client.post(
            "/api/files/upload",
            files={"file": ("notes.txt", b"Hello document", "text/plain")},
            headers=headers,
        )
        assert upload.status_code == 201
        att_id = upload.json()["id"]

        conv_id = (await client.post("/api/conversations", headers=headers)).json()["id"]

        first_res = await client.post(
            f"/api/conversations/{conv_id}/messages/stream",
            json={"content": "Premier message", "attachment_ids": [att_id, att_id]},
            headers=headers,
        )
        assert first_res.status_code == 200
        first_meta = next(p for n, p in parse_sse_events(first_res.text) if n == "meta")
        first_user_id = first_meta["user_message_id"]

        steal_res = await client.post(
            f"/api/conversations/{conv_id}/messages/stream",
            json={"content": "Second message voleur", "attachment_ids": [att_id]},
            headers=headers,
        )
        assert steal_res.status_code == 400

        detail_after_steal = (
            await client.get(f"/api/conversations/{conv_id}", headers=headers)
        ).json()
        assert len(detail_after_steal["messages"][0]["attachments"]) == 1
        assert detail_after_steal["messages"][0]["attachments"][0]["id"] == att_id

        edit_res = await client.post(
            f"/api/conversations/{conv_id}/messages/stream",
            json={
                "content": "Premier message modifié",
                "replace_message_id": first_user_id,
                "attachment_ids": [att_id],
            },
            headers=headers,
        )
        assert edit_res.status_code == 200
        detail_after_edit = (
            await client.get(f"/api/conversations/{conv_id}", headers=headers)
        ).json()
        assert len(detail_after_edit["messages"]) == 2
        assert [a["id"] for a in detail_after_edit["messages"][0]["attachments"]] == [att_id]


@pytest.mark.asyncio
async def test_file_backed_sqlite_enables_wal_and_busy_timeout(make_client) -> None:
    client, _ = await make_client()
    db_manager = client._transport.app.state.db_manager
    async with client, db_manager.session_factory() as session:
        journal_mode = (await session.execute(text("PRAGMA journal_mode"))).scalar_one()
        busy_timeout = (await session.execute(text("PRAGMA busy_timeout"))).scalar_one()
        foreign_keys = (await session.execute(text("PRAGMA foreign_keys"))).scalar_one()
        assert str(journal_mode).lower() == "wal"
        assert int(busy_timeout) == 5000
        assert int(foreign_keys) == 1
