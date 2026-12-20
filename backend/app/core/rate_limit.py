import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import HTTPException, Request, status

MINUTE_WINDOW_SECONDS = 60.0
DAY_WINDOW_SECONDS = 86400.0
DEFAULT_MAX_TRACKED_KEYS = 10_000


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    retry_after: int = 0
    limit_type: str | None = None
    remaining_minute: int = 0
    remaining_day: int = 0


def extract_client_ip(
    request: Request,
    *,
    trust_proxy_headers: bool = False,
    trusted_proxy_hops: int = 1,
) -> str:
    if trust_proxy_headers:
        forwarded_for = request.headers.get("x-forwarded-for")
        if forwarded_for:
            hops = [hop.strip() for hop in forwarded_for.split(",") if hop.strip()]
            if hops:
                hop_index = max(0, len(hops) - max(1, trusted_proxy_hops))
                return hops[hop_index]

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
        max_tracked_keys: int = DEFAULT_MAX_TRACKED_KEYS,
    ) -> None:
        self.per_minute = per_minute
        self.per_day = per_day
        self.max_tracked_keys = max(1, max_tracked_keys)
        self._clock = clock or time.monotonic
        self._day_buckets: dict[str, deque[float]] = {}
        self._minute_buckets: dict[str, deque[float]] = {}

    def _prune(self, bucket: deque[float], cutoff: float) -> None:
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def _evict_expired(self, now: float) -> None:
        day_cutoff = now - DAY_WINDOW_SECONDS
        while self._day_buckets:
            oldest_key, oldest_bucket = next(iter(self._day_buckets.items()))
            if not oldest_bucket or oldest_bucket[-1] <= day_cutoff:
                del self._day_buckets[oldest_key]
                self._minute_buckets.pop(oldest_key, None)
            else:
                break

        minute_cutoff = now - MINUTE_WINDOW_SECONDS
        while self._minute_buckets:
            oldest_key, oldest_bucket = next(iter(self._minute_buckets.items()))
            if not oldest_bucket or oldest_bucket[-1] <= minute_cutoff:
                del self._minute_buckets[oldest_key]
            else:
                break

    def check(self, key: str) -> RateLimitDecision:
        now = self._clock()
        self._evict_expired(now)

        minute_bucket = self._minute_buckets.get(key)
        if minute_bucket is not None:
            self._prune(minute_bucket, now - MINUTE_WINDOW_SECONDS)
            if not minute_bucket:
                del self._minute_buckets[key]
                minute_bucket = None

        day_bucket = self._day_buckets.get(key)
        if day_bucket is not None:
            self._prune(day_bucket, now - DAY_WINDOW_SECONDS)
            if not day_bucket:
                del self._day_buckets[key]
                day_bucket = None

        minute_count = len(minute_bucket) if minute_bucket is not None else 0
        day_count = len(day_bucket) if day_bucket is not None else 0

        if minute_count >= self.per_minute:
            retry_after = (
                max(1, math.ceil(MINUTE_WINDOW_SECONDS - (now - minute_bucket[0])))
                if minute_bucket
                else int(MINUTE_WINDOW_SECONDS)
            )
            return RateLimitDecision(
                allowed=False,
                retry_after=retry_after,
                limit_type="minute",
                remaining_minute=0,
                remaining_day=max(0, self.per_day - day_count),
            )

        if day_count >= self.per_day:
            retry_after = (
                max(1, math.ceil(DAY_WINDOW_SECONDS - (now - day_bucket[0])))
                if day_bucket
                else int(DAY_WINDOW_SECONDS)
            )
            return RateLimitDecision(
                allowed=False,
                retry_after=retry_after,
                limit_type="day",
                remaining_minute=max(0, self.per_minute - minute_count),
                remaining_day=0,
            )

        if key not in self._day_buckets:
            while len(self._day_buckets) >= self.max_tracked_keys:
                evicted_key = next(iter(self._day_buckets))
                del self._day_buckets[evicted_key]
                self._minute_buckets.pop(evicted_key, None)

        if minute_bucket is None:
            minute_bucket = deque()
        else:
            del self._minute_buckets[key]
        minute_bucket.append(now)
        self._minute_buckets[key] = minute_bucket

        if day_bucket is None:
            day_bucket = deque()
        else:
            del self._day_buckets[key]
        day_bucket.append(now)
        self._day_buckets[key] = day_bucket

        return RateLimitDecision(
            allowed=True,
            remaining_minute=max(0, self.per_minute - len(minute_bucket)),
            remaining_day=max(0, self.per_day - len(day_bucket)),
        )

    def enforce(
        self,
        request: Request,
        *,
        trust_proxy_headers: bool = False,
        trusted_proxy_hops: int = 1,
    ) -> RateLimitDecision:
        client_ip = extract_client_ip(
            request,
            trust_proxy_headers=trust_proxy_headers,
            trusted_proxy_hops=trusted_proxy_hops,
        )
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
