import hmac
from fastapi import Header, HTTPException, status
from app.config import get_settings


def verify_internal_secret(
    x_internal_secret: str | None = Header(default=None),
) -> str:
    """
    FastAPI Dependency (like Express middleware) ensuring only dropCartServer
    can call internal AI endpoints using the shared X-Internal-Secret header.
    """
    settings = get_settings()
    if not x_internal_secret or not hmac.compare_digest(
        x_internal_secret, settings.ai_internal_secret
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: invalid or missing X-Internal-Secret",
        )
    return x_internal_secret
