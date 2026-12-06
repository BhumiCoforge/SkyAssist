"""Tiny in-memory rate limiter (per client IP, sliding one-minute window).

Protects the endpoints that cost money or hold inventory: /chat and /rag/ask call a paid LLM, and
POST /bookings reserves seats for 15 minutes. State is per process, so with several workers use a
shared store (Redis) or a gateway/WAF instead. Behind a reverse proxy, make sure the proxy passes the
real client address (uvicorn --proxy-headers), otherwise everyone shares one bucket."""
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from config import settings

_hits: dict[str, deque] = defaultdict(deque)


def reset() -> None:
    _hits.clear()


def limiter(name: str, setting: str, window: float = 60.0):
    """FastAPI dependency factory. `setting` is the name of the Settings field holding the limit."""
    def check(request: Request) -> None:
        limit = int(getattr(settings, setting))
        if limit <= 0:                                  # 0 disables the limit
            return
        key = f"{name}:{request.client.host if request.client else 'unknown'}"
        now = time.monotonic()
        q = _hits[key]
        while q and now - q[0] > window:
            q.popleft()
        if len(q) >= limit:
            retry = max(1, int(window - (now - q[0])))
            raise HTTPException(429, f"Too many requests. Please wait {retry} seconds and try again.",
                                headers={"Retry-After": str(retry)})
        q.append(now)
    return check


limit_chat = limiter("chat", "rate_limit_chat_per_min")
limit_booking = limiter("booking", "rate_limit_booking_per_min")