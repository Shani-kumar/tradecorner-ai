import json
from app import db


async def log_ai_trace(
    *,
    request_id: str | None,
    store_id: str | None,
    user_id: str | None,
    endpoint: str,
    user_query: str,
    retrieved_chunk_ids: list[str] | None = None,
    tool_calls: list[str] | None = None,
    model: str | None = None,
    latency_ms: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    error: str | None = None,
) -> None:
    """Persist structured AI execution trace to PostgreSQL `ai_traces`."""
    if db.pool is None:
        return

    # Rough Llama 3.3 70B Groq estimate (~$0.59/1M input, $0.79/1M output)
    est_cost = (input_tokens * 0.00000059) + (output_tokens * 0.00000079)

    try:
        async with db.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO ai_traces (
                        request_id, store_id, user_id, endpoint, user_query,
                        retrieved_chunk_ids, tool_calls, model, latency_ms,
                        input_tokens, output_tokens, estimated_cost_usd, error
                    )
                    VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        request_id,
                        store_id,
                        user_id,
                        endpoint,
                        user_query[:1000],
                        json.dumps(retrieved_chunk_ids or []),
                        json.dumps(tool_calls or []),
                        model,
                        latency_ms,
                        input_tokens,
                        output_tokens,
                        round(est_cost, 6),
                        error,
                    ),
                )
            await conn.commit()
    except Exception:
        pass
