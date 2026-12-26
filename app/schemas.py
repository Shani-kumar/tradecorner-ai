from typing import Literal
from pydantic import BaseModel, Field


class InternalPingRequest(BaseModel):
    """Pydantic schema (like TypeScript interface + Zod validation)."""

    store_id: str | None = Field(default=None, description="Verified tenant store UUID from Node.js")
    user_id: str | None = Field(default=None, description="Verified user UUID from JWT")
    role: Literal["GUEST", "USER", "ADMIN", "OWNER", "SUPER_ADMIN"] = "GUEST"
    request_id: str | None = Field(default=None, description="Correlation X-Request-Id from Node.js")
    message: str = Field(min_length=1, max_length=500)


class InternalPingResponse(BaseModel):
    status: Literal["ok"]
    service: str
    store_id: str | None
    role: str
    request_id: str | None
    echo: str


class RagSyncRequest(BaseModel):
    store_id: str | None = Field(default=None, description="Null syncs platform docs; UUID syncs that store")


class RagSearchRequest(BaseModel):
    store_id: str | None = Field(default=None, description="Null searches platform docs; UUID searches that store")
    query: str = Field(min_length=1, max_length=500)
    limit: int = Field(default=5, ge=1, le=20)


class SupportChatRequest(BaseModel):
    store_id: str | None = None
    user_id: str | None = None
    role: str = "GUEST"
    message: str = Field(min_length=1, max_length=800)
    history: list[dict[str, str]] = Field(default_factory=list)


class AdminCopilotRequest(BaseModel):
    store_id: str = Field(min_length=1, description="Required store UUID")
    user_id: str | None = None
    role: Literal["OWNER", "ADMIN", "SUPER_ADMIN"]
    question: str = Field(min_length=1, max_length=600)


class LogTriageRequest(BaseModel):
    user_id: str | None = None
    role: Literal["SUPER_ADMIN"]
    hours: int = Field(default=24, ge=1, le=168)
    limit: int = Field(default=20, ge=1, le=50)


