import redis.asyncio as aioredis
from fastapi import HTTPException, status
from app.config import get_settings

redis_client: aioredis.Redis | None = None


async def init_redis() -> None:
    """Initialize async Redis client (like ioredis in Node.js)."""
    global redis_client
    settings = get_settings()
    redis_client = aioredis.from_url(
        settings.redis_url,
        decode_responses=True,
        socket_connect_timeout=2,
    )
    try:
        await redis_client.ping()
    except Exception:
        # Fail-open gracefully if local Redis isn't running
        pass


async def close_redis() -> None:
    global redis_client
    if redis_client is not None:
        await redis_client.aclose()
        redis_client = None


async def check_redis_health() -> bool:
    if redis_client is None:
        return False
    try:
        return bool(await redis_client.ping())
    except Exception:
        return False


async def enforce_rate_limit(
    key_prefix: str,
    identifier: str,
    max_requests: int = 30,
    window_seconds: int = 60,
) -> None:
    """Sliding per-store / per-user Redis rate limiter (fail-open if Redis offline)."""
    if redis_client is None:
        return
    try:
        key = f"ratelimit:{key_prefix}:{identifier}"
        current = await redis_client.incr(key)
        if current == 1:
            await redis_client.expire(key, window_seconds)
        if current > max_requests:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many AI requests. Please wait a minute and try again.",
            )
    except HTTPException:
        raise
    except Exception:
        return
