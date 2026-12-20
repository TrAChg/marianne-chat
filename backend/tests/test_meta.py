import pytest


@pytest.mark.asyncio
async def test_health_models_and_personas(make_client) -> None:
    client, _ = await make_client(settings_overrides={"GEMINI_API_KEY": ""})
    async with client:
        health_res = await client.get("/api/health")
        assert health_res.status_code == 200
        health_body = health_res.json()
        assert health_body["status"] == "ok"
        assert health_body["service"] == "marianne-chat"
        assert health_body["api_key_configured"] is False

        models_res = await client.get("/api/models")
        assert models_res.status_code == 200
        models_body = models_res.json()
        assert models_body["default_model"] == "auto"
        assert models_body["fallback_chain"] == [
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemma-4-31b-it",
            "gemma-4-26b-a4b-it",
        ]
        assert models_body["flagship_models"] == [
            "gemini-3.8-flash",
            "gemini-4-hydrogen",
        ]
        returned_ids = {m["id"] for m in models_body["models"]}
        assert {
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemma-4-31b-it",
            "gemma-4-26b-a4b-it",
            "gemini-3.8-flash",
            "gemini-4-hydrogen",
        }.issubset(returned_ids)

        personas_res = await client.get("/api/personas")
        assert personas_res.status_code == 200
        personas = personas_res.json()
        assert [p["id"] for p in personas] == [
            "general",
            "engineer",
            "academic",
            "documents",
        ]
        assert all(p["system_prompt"] for p in personas)


@pytest.mark.asyncio
async def test_security_headers_present_on_responses(make_client) -> None:
    client, _ = await make_client()
    expected_headers = {
        "x-content-type-options": "nosniff",
        "referrer-policy": "strict-origin-when-cross-origin",
        "x-frame-options": "DENY",
        "permissions-policy": "camera=(), microphone=(), geolocation=()",
    }
    async with client:
        for path in ("/api/health", "/api/models", "/api/does-not-exist"):
            response = await client.get(path)
            for header, expected_value in expected_headers.items():
                assert response.headers.get(header) == expected_value
