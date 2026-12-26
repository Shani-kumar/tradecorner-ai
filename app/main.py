import time
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, Header
from app.config import get_settings
from app.copilot import run_admin_copilot
from app.db import check_db_health, close_db_pool, init_db_pool
from app.rag import retrieve_relevant_chunks, sync_platform_knowledge, sync_store_knowledge
from app.redis_client import check_redis_health, close_redis, enforce_rate_limit, init_redis
from app.schemas import (
    AdminCopilotRequest,
    InternalPingRequest,
    InternalPingResponse,
    LogTriageRequest,
    RagSearchRequest,
    RagSyncRequest,
    SupportChatRequest,
)
from app.security import verify_internal_secret
from app.support import run_customer_support
from app.traces import log_ai_trace
from app.triage import run_log_triage

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Startup & shutdown lifecycle (replaces top-level DB/Redis init in Express)."""
    await init_db_pool()
    await init_redis()
    yield
    await close_redis()
    await close_db_pool()


app = FastAPI(
    title="TradeCorner AI Service",
    version="0.2.0",
    description="Python FastAPI AI microservice for TradeCorner",
    lifespan=lifespan,
)


@app.get("/")
async def root() -> dict[str, str]:
    """Root welcome endpoint (like app.get('/') in Express)."""
    return {
        "status": "ok",
        "service": "tradecorner-ai",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
async def health_check() -> dict[str, object]:
    """Public health endpoint reporting Postgres, pgvector, and Redis status."""
    db_status = await check_db_health()
    redis_ok = await check_redis_health()
    return {
        "status": "ok" if db_status.get("connected") else "degraded",
        "service": "tradecorner-ai",
        "environment": settings.environment,
        "postgres": db_status,
        "redis": "connected" if redis_ok else "unavailable",
    }


@app.post(
    "/internal/ping",
    response_model=InternalPingResponse,
    dependencies=[Depends(verify_internal_secret)],
)
async def internal_ping(
    payload: InternalPingRequest,
    x_request_id: str | None = Header(default=None),
) -> InternalPingResponse:
    """Protected endpoint verifying Node.js -> Python internal auth & Pydantic validation."""
    return InternalPingResponse(
        status="ok",
        service="tradecorner-ai",
        store_id=payload.store_id,
        role=payload.role,
        request_id=payload.request_id or x_request_id,
        echo=payload.message,
    )


@app.post(
    "/internal/rag/sync",
    dependencies=[Depends(verify_internal_secret)],
)
async def internal_rag_sync(payload: RagSyncRequest) -> dict[str, object]:
    """Index platform docs or a specific store's policies + products into pgvector."""
    if not payload.store_id:
        count = await sync_platform_knowledge()
        return {"status": "ok", "scope": "platform", "indexed": count}
    counts = await sync_store_knowledge(payload.store_id)
    return {"status": "ok", "scope": payload.store_id, "indexed": counts}


@app.post(
    "/internal/rag/search",
    dependencies=[Depends(verify_internal_secret)],
)
async def internal_rag_search(
    payload: RagSearchRequest,
    x_request_id: str | None = Header(default=None),
) -> dict[str, object]:
    """Retrieve store-isolated RAG chunks and record an ai_traces entry."""
    started = time.perf_counter()
    chunks = await retrieve_relevant_chunks(
        query=payload.query,
        store_id=payload.store_id,
        limit=payload.limit,
    )
    latency_ms = int((time.perf_counter() - started) * 1000)

    await log_ai_trace(
        request_id=x_request_id,
        store_id=payload.store_id,
        user_id=None,
        endpoint="/internal/rag/search",
        user_query=payload.query,
        retrieved_chunk_ids=[c["id"] for c in chunks],
        model=settings.gemini_embed_model if settings.gemini_api_key else "sql-keyword-fallback",
        latency_ms=latency_ms,
    )
    return {"status": "ok", "count": len(chunks), "chunks": chunks}


@app.post(
    "/internal/support",
    dependencies=[Depends(verify_internal_secret)],
)
async def internal_support(
    payload: SupportChatRequest,
    x_request_id: str | None = Header(default=None),
) -> dict[str, object]:
    """Multi-tenant RAG Customer Support + Live Order lookup."""
    await enforce_rate_limit("py:support", payload.store_id or "platform", max_requests=30, window_seconds=60)
    result = await run_customer_support(
        message=payload.message,
        history=payload.history,
        store_id=payload.store_id,
        user_id=payload.user_id,
        request_id=x_request_id,
    )
    return {"status": "ok", "data": result}


@app.post(
    "/internal/admin/copilot",
    dependencies=[Depends(verify_internal_secret)],
)
async def internal_admin_copilot(
    payload: AdminCopilotRequest,
    x_request_id: str | None = Header(default=None),
) -> dict[str, object]:
    """Store Admin Business Copilot: Read-only Text-to-SQL + HITL proposals."""
    await enforce_rate_limit("py:copilot", payload.store_id, max_requests=20, window_seconds=60)
    result = await run_admin_copilot(
        question=payload.question,
        store_id=payload.store_id,
        user_id=payload.user_id,
        request_id=x_request_id,
    )
    return {"status": "ok", "data": result}


@app.post(
    "/internal/admin/log-triage",
    dependencies=[Depends(verify_internal_secret)],
)
async def internal_log_triage(
    payload: LogTriageRequest,
    x_request_id: str | None = Header(default=None),
) -> dict[str, object]:
    """Super Admin Log Triage Agent: inspects system_logs + ai_traces."""
    result = await run_log_triage(
        hours=payload.hours,
        limit=payload.limit,
        user_id=payload.user_id,
        request_id=x_request_id,
    )
    return {"status": "ok", "data": result}
