import json
import time
from typing import Any
from app import db
from app.config import get_settings
from app.llm import chat_completion
from app.traces import log_ai_trace


async def fetch_recent_system_logs(hours: int = 24, limit: int = 20) -> list[dict[str, Any]]:
    """Fetch recent ERROR/WARN rows from system_logs for triage & MCP debugging."""
    if db.pool is None:
        return []
    async with db.pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id, service, status_code, method, path, request_id, store_id, user_id, message, stack_trace, created_at
                FROM system_logs
                WHERE created_at >= NOW() - (%s * INTERVAL '1 hour')
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (hours, limit),
            )
            rows = await cur.fetchall()

    return [
        {
            "id": str(r["id"]),
            "service": r["service"],
            "status_code": r["status_code"],
            "method": r["method"],
            "path": r["path"],
            "request_id": r["request_id"],
            "store_id": r["store_id"],
            "user_id": r["user_id"],
            "message": r["message"],
            "stack_trace": (r["stack_trace"] or "")[:500],
            "created_at": r["created_at"].isoformat() if r["created_at"] else None,
        }
        for r in rows
    ]


async def fetch_recent_ai_traces(hours: int = 24, limit: int = 20) -> list[dict[str, Any]]:
    """Fetch recent ai_traces (errors or slow runs) for observability."""
    if db.pool is None:
        return []
    async with db.pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id, request_id, store_id, endpoint, model, latency_ms, error, created_at
                FROM ai_traces
                WHERE created_at >= NOW() - (%s * INTERVAL '1 hour')
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (hours, limit),
            )
            rows = await cur.fetchall()

    return [
        {
            "id": str(r["id"]),
            "request_id": r["request_id"],
            "store_id": r["store_id"],
            "endpoint": r["endpoint"],
            "model": r["model"],
            "latency_ms": r["latency_ms"],
            "error": r["error"],
            "created_at": r["created_at"].isoformat() if r["created_at"] else None,
        }
        for r in rows
    ]


async def run_log_triage(
    hours: int = 24,
    limit: int = 20,
    user_id: str | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Summarize recent production errors and slow/failed AI traces for Super Admin."""
    t0 = time.perf_counter()
    settings = get_settings()
    logs = await fetch_recent_system_logs(hours=hours, limit=limit)
    traces = await fetch_recent_ai_traces(hours=hours, limit=limit)
    error_traces = [t for t in traces if t.get("error")]

    if not logs and not error_traces:
        summary = f"All clear: 0 system_logs errors and 0 failed ai_traces in the last {hours}h."
        model_used = "deterministic-triage"
    elif settings.groq_api_key:
        prompt = (
            f"System Logs ({len(logs)} rows):\n{json.dumps(logs[:10], ensure_ascii=False)}\n\n"
            f"Failed AI Traces ({len(error_traces)} rows):\n{json.dumps(error_traces[:10], ensure_ascii=False)}"
        )
        summary = await chat_completion(
            system_prompt=(
                "You are a Senior SRE triaging TradeCorner production logs. "
                "Group errors by root cause, list affected endpoints/store_ids/request_ids, "
                "and give concise next-step fixes."
            ),
            user_prompt=prompt,
        )
        model_used = settings.groq_model
    else:
        top_msgs = [f"[{l['service']}] {l['message']} (req={l['request_id']})" for l in logs[:5]]
        summary = (
            f"Triage Summary (last {hours}h): {len(logs)} system_logs entries, "
            f"{len(error_traces)} failed ai_traces out of {len(traces)} total.\n"
            + ("\n".join(f"• {m}" for m in top_msgs) if top_msgs else "• No system_logs recorded.")
        )
        model_used = "deterministic-triage"

    latency_ms = int((time.perf_counter() - t0) * 1000)
    await log_ai_trace(
        request_id=request_id,
        store_id=None,
        user_id=user_id,
        endpoint="/internal/admin/log-triage",
        user_query=f"triage hours={hours} limit={limit}",
        model=model_used,
        latency_ms=latency_ms,
    )

    return {
        "summary": summary,
        "system_logs_count": len(logs),
        "failed_ai_traces_count": len(error_traces),
        "recent_logs": logs[:10],
        "recent_traces": traces[:10],
    }
