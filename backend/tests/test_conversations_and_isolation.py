import pytest

from tests.conftest import FakeChunk, parse_sse_events


@pytest.mark.asyncio
async def test_client_session_isolation_same_ip(make_client) -> None:
    client, _ = await make_client()
    async with client:
        headers_a = {"X-Client-ID": "visitor-aaaaaaaa", "X-Forwarded-For": "203.0.113.10"}
        headers_b = {"X-Client-ID": "visitor-bbbbbbbb", "X-Forwarded-For": "203.0.113.10"}

        create_a = await client.post(
            "/api/conversations",
            json={"title": "Recruiter A Notes"},
            headers=headers_a,
        )
        assert create_a.status_code == 201
        conv_a_id = create_a.json()["id"]

        create_b = await client.post(
            "/api/conversations",
            json={"title": "Recruiter B Notes"},
            headers=headers_b,
        )
        assert create_b.status_code == 201
        conv_b_id = create_b.json()["id"]

        list_a = await client.get("/api/conversations", headers=headers_a)
        assert [c["id"] for c in list_a.json()] == [conv_a_id]

        list_b = await client.get("/api/conversations", headers=headers_b)
        assert [c["id"] for c in list_b.json()] == [conv_b_id]

        cross_get = await client.get(f"/api/conversations/{conv_a_id}", headers=headers_b)
        assert cross_get.status_code == 404

        cross_patch = await client.patch(
            f"/api/conversations/{conv_a_id}",
            json={"title": "Hijacked"},
            headers=headers_b,
        )
        assert cross_patch.status_code == 404

        cross_delete = await client.delete(f"/api/conversations/{conv_a_id}", headers=headers_b)
        assert cross_delete.status_code == 404


@pytest.mark.asyncio
async def test_ip_fallback_isolation_without_client_header(make_client) -> None:
    client, _ = await make_client()
    async with client:
        res_ip1 = await client.post(
            "/api/conversations",
            json={"title": "From IP 1"},
            headers={"X-Forwarded-For": "198.51.100.1"},
        )
        assert res_ip1.status_code == 201
        conv_id = res_ip1.json()["id"]

        same_ip_list = await client.get(
            "/api/conversations", headers={"X-Forwarded-For": "198.51.100.1"}
        )
        assert [c["id"] for c in same_ip_list.json()] == [conv_id]

        other_ip_list = await client.get(
            "/api/conversations", headers={"X-Forwarded-For": "198.51.100.2"}
        )
        assert other_ip_list.json() == []


@pytest.mark.asyncio
async def test_conversation_crud_and_search(make_client) -> None:
    async def handler(_model, _contents, _config):
        yield FakeChunk("Quantum entanglement summary")

    client, _ = await make_client(stream_handler=handler)
    headers = {"X-Client-ID": "visitor-crud-001"}

    async with client:
        c1 = (
            await client.post(
                "/api/conversations",
                json={"title": "Budget Public 2026", "persona_id": "academic"},
                headers=headers,
            )
        ).json()
        c2 = (
            await client.post(
                "/api/conversations",
                json={"title": "Physics Session", "persona_id": "engineer"},
                headers=headers,
            )
        ).json()

        stream_res = await client.post(
            f"/api/conversations/{c2['id']}/messages/stream",
            json={"content": "Explain Bell inequalities"},
            headers=headers,
        )
        assert stream_res.status_code == 200
        events = parse_sse_events(stream_res.text)
        assert any(evt == "done" for evt, _ in events)

        search_title = await client.get("/api/conversations?q=Budget", headers=headers)
        assert [c["id"] for c in search_title.json()] == [c1["id"]]

        search_message = await client.get("/api/conversations?q=entanglement", headers=headers)
        assert [c["id"] for c in search_message.json()] == [c2["id"]]

        patch_res = await client.patch(
            f"/api/conversations/{c1['id']}",
            json={
                "title": "Note de synthèse 2026",
                "system_prompt": "Réponds uniquement par points clés.",
                "model_id": "gemini-3.8-flash",
            },
            headers=headers,
        )
        assert patch_res.status_code == 200
        patched = patch_res.json()
        assert patched["title"] == "Note de synthèse 2026"
        assert patched["system_prompt"] == "Réponds uniquement par points clés."
        assert patched["model_id"] == "gemini-3.8-flash"

        clear_prompt_res = await client.patch(
            f"/api/conversations/{c1['id']}",
            json={"system_prompt": ""},
            headers=headers,
        )
        assert clear_prompt_res.status_code == 200
        assert clear_prompt_res.json()["system_prompt"] is None

        del_res = await client.delete(f"/api/conversations/{c1['id']}", headers=headers)
        assert del_res.status_code == 204

        missing = await client.get(f"/api/conversations/{c1['id']}", headers=headers)
        assert missing.status_code == 404
