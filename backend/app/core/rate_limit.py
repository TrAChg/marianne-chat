import math
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import HTTPException, Request, status

MINUTE_WINDOW_SECONDS = 60.0
DAY_WINDOW_SECONDS = 86400.0


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    retry_after: int = 0
    limit_type: str | None = None
    remaining_minute: int = 0
    remaining_day: int = 0


def extract_client_ip(request: Request) -> str:
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        first_hop = forwarded_for.split(",")[0].strip()
        if first_hop:
            return first_hop

    real_ip = request.headers.get("x-real-ip")
    if real_ip and real_ip.strip():
        return real_ip.strip()

    if request.client and request.client.host:
        return request.client.host

    return "127.0.0.1"


class SlidingWindowRateLimiter:
    def __init__(
        self,
        per_minute: int,
        per_day: int,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.per_minute = per_minute
        self.per_day = per_day
        self._clock = clock or time.monotonic
        self._day_buckets: dict[str, deque[float]] = defaultdict(deque)
        self._minute_buckets: dict[str, deque[float]] = defaultdict(deque)

    def _prune(self, bucket: deque[float], cutoff: float) -> None:
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def check(self, key: str) -> RateLimitDecision:
        now = self._clock()
        minute_bucket = self._minute_buckets[key]
        day_bucket = self._day_buckets[key]

        self._prune(minute_bucket, now - MINUTE_WINDOW_SECONDS)
        self._prune(day_bucket, now - DAY_WINDOW_SECONDS)

        if len(minute_bucket) >= self.per_minute:
            retry_after = max(1, math.ceil(MINUTE_WINDOW_SECONDS - (now - minute_bucket[0])))
            return RateLimitDecision(
                allowed=False,
                retry_after=retry_after,
                limit_type="minute",
                remaining_minute=0,
                remaining_day=max(0, self.per_day - len(day_bucket)),
            )

        if len(day_bucket) >= self.per_day:
            retry_after = max(1, math.ceil(DAY_WINDOW_SECONDS - (now - day_bucket[0])))
            return RateLimitDecision(
                allowed=False,
                retry_after=retry_after,
                limit_type="day",
                remaining_minute=max(0, self.per_minute - len(minute_bucket)),
                remaining_day=0,
            )

        minute_bucket.append(now)
        day_bucket.append(now)

        return RateLimitDecision(
            allowed=True,
            remaining_minute=max(0, self.per_minute - len(minute_bucket)),
            remaining_day=max(0, self.per_day - len(day_bucket)),
        )

    def enforce(self, request: Request) -> RateLimitDecision:
        client_ip = extract_client_ip(request)
        decision = self.check(client_ip)
        if not decision.allowed:
            window_label = (
                f"{self.per_minute} requests per minute"
                if decision.limit_type == "minute"
                else f"{self.per_day} requests per day"
            )
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "error": "rate_limit_exceeded",
                    "message": f"Rate limit exceeded ({window_label}). Please retry shortly.",
                    "limit_type": decision.limit_type,
                    "retry_after": decision.retry_after,
                },
                headers={"Retry-After": str(decision.retry_after)},
            )
        return decision

    def reset(self) -> None:
        self._minute_buckets.clear()
        self._day_buckets.clear()
