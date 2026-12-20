import pytest

from app.core.rate_limit import SlidingWindowRateLimiter
from tests.conftest import FakeChunk


def test_sliding_window_minute_and_day_limits() -> None:
    now = [1000.0]
    limiter = SlidingWindowRateLimiter(per_minute=2, per_day=3, clock=lambda: now[0])

    assert limiter.check("10.0.0.1").allowed is True
    assert limiter.check("10.0.0.1").allowed is True

    blocked_min = limiter.check("10.0.0.1")
    assert blocked_min.allowed is False
    assert blocked_min.limit_type == "minute"
    assert blocked_min.retry_after >= 1

    now[0] += 61.0
    assert limiter.check("10.0.0.1").allowed is True

    now[0] += 61.0
    blocked_day = limiter.check("10.0.0.1")
    assert blocked_day.allowed is False
    assert blocked_day.limit_type == "day"
    assert blocked_day.retry_after > 60

    assert limiter.check("10.0.0.2").allowed is True


@pytest.mark.asyncio
async def test_http_429_rate_limit_enforced_per_forwarded_ip(make_client) -> None:
    async def handler(_model, _contents, _config):
        yield FakeChunk("OK")

    limiter = SlidingWindowRateLimiter(per_minute=2, per_day=10)
    client, _ = await make_client(stream_handler=handler, rate_limiter=limiter)

    async with client:
        headers_ip1 = {"X-Client-ID": "client-rate-001", "X-Forwarded-For": "192.0.2.50, 10.0.0.1"}
        headers_ip2 = {"X-Client-ID": "client-rate-002", "X-Forwarded-For": "192.0.2.51"}

        conv1 = (await client.post("/api/conversations", headers=headers_ip1)).json()["id"]
        conv2 = (await client.post("/api/conversations", headers=headers_ip2)).json()["id"]

        r1 = await client.post(
            f"/api/conversations/{conv1}/messages/stream",
            json={"content": "First"},
            headers=headers_ip1,
        )
        r2 = await client.post(
            f"/api/conversations/{conv1}/messages/stream",
            json={"content": "Second"},
            headers=headers_ip1,
        )
        r3 = await client.post(
            f"/api/conversations/{conv1}/messages/stream",
            json={"content": "Third"},
            headers=headers_ip1,
        )

        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r3.status_code == 429
        assert "retry-after" in r3.headers
        assert int(r3.headers["retry-after"]) >= 1
        assert r3.json()["detail"]["error"] == "rate_limit_exceeded"

        r_other_ip = await client.post(
            f"/api/conversations/{conv2}/messages/stream",
            json={"content": "Different visitor IP"},
            headers=headers_ip2,
        )
        assert r_other_ip.status_code == 200
