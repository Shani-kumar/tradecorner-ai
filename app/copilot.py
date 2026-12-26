import json
import re
import time
from app import db
from app.config import get_settings
from app.llm import chat_completion
from app.traces import log_ai_trace

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|create|grant|revoke|copy|execute|call|pg_sleep|razorpaykeysecret|password|refreshtoken)\b",
    re.IGNORECASE,
)

SCHEMA_HINT = """
PostgreSQL Tables (ALWAYS use double quotes around camelCase table/column names, and ALWAYS filter by "storeId" = %(store_id)s):
- "Product"(id, "storeId", name, brand, category, price, stock, "isActive", rating, "reviewsCount", "createdAt")
- "Order"(id, "storeId", "userId", "totalAmount", status, "paymentMethod", "paymentStatus", "shippingCity", "shippingPostalCode", "createdAt")
  - status enum: 'PLACED','PROCESSING','SHIPPED','DELIVERED','CANCELLED','RETURN_REQUESTED','RETURN_APPROVED','RETURNED'
- "OrderItem"(id, "orderId", "productId", name, price, quantity)
"""


def validate_safe_select_sql(raw_sql: str) -> str:
    """
    Defense-in-depth SQL validator:
    - Single SELECT/WITH query only
    - No comments, semicolons, or mutating/sensitive keywords
    - Must bind %(store_id)s for strict tenant isolation
    """
    sql = raw_sql.strip().rstrip(";")
    if not re.match(r"^(select|with)\b", sql, re.IGNORECASE):
        raise ValueError("Only SELECT queries are allowed.")
    if ";" in sql or "--" in sql or "/*" in sql:
        raise ValueError("Multi-statements and SQL comments are blocked.")
    if FORBIDDEN_SQL_PATTERN.search(sql):
        raise ValueError("Query contains forbidden keywords or sensitive columns.")
    if "%(store_id)s" not in sql:
        raise ValueError('Query must filter by "storeId" = %(store_id)s.')
    if not re.search(r"\blimit\s+\d+\b", sql, re.IGNORECASE):
        sql = f"{sql} LIMIT 25"
    return sql


async def run_readonly_sql(sql: str, store_id: str) -> list[dict]:
    """Execute validated SELECT inside a PostgreSQL READ ONLY transaction with 3s timeout."""
    safe_sql = validate_safe_select_sql(sql)
    if db.pool is None:
        return []
    async with db.pool.connection() as conn:
        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute("SET LOCAL TRANSACTION READ ONLY;")
                await cur.execute("SET LOCAL statement_timeout = '3000ms';")
                await cur.execute(safe_sql, {"store_id": store_id})
                rows = await cur.fetchall()
                return [dict(r) for r in rows]


async def _fallback_store_summary(store_id: str) -> dict:
    if db.pool is None:
        return {}
    async with db.pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    COUNT(*)::int AS total_orders,
                    COALESCE(SUM(CASE WHEN status NOT IN ('CANCELLED','RETURNED') THEN "totalAmount" ELSE 0 END), 0)::float AS total_revenue,
                    COUNT(*) FILTER (WHERE status IN ('PLACED','PROCESSING'))::int AS pending_dispatch,
                    COUNT(*) FILTER (WHERE status = 'RETURN_REQUESTED')::int AS return_requests
                FROM "Order"
                WHERE "storeId" = %s;
                """,
                (store_id,),
            )
            order_stats = dict(await cur.fetchone() or {})
            await cur.execute(
                """
                SELECT name, stock, price::float
                FROM "Product"
                WHERE "storeId" = %s AND "isActive" = true AND stock <= 5
                ORDER BY stock ASC
                LIMIT 5;
                """,
                (store_id,),
            )
            low_stock = [dict(r) for r in await cur.fetchall()]
    return {**order_stats, "low_stock": low_stock}


async def run_admin_copilot(
    *,
    question: str,
    store_id: str,
    user_id: str | None = None,
    request_id: str | None = None,
) -> dict:
    """Store Admin Business Copilot: Read-Only Text-to-SQL + HITL confirmation for mutations."""
    started = time.perf_counter()
    settings = get_settings()
    tool_calls: list[str] = []
    in_tok = 0
    out_tok = 0
    err_msg: str | None = None

    # Detect mutating intent -> propose HITL confirmation instead of executing directly
    if re.search(r"\b(mark|update|change|cancel|delete|ship)\b.*\b(order|product|stock|status)\b", question, re.I):
        latency_ms = int((time.perf_counter() - started) * 1000)
        await log_ai_trace(
            request_id=request_id,
            store_id=store_id,
            user_id=user_id,
            endpoint="/internal/admin/copilot",
            user_query=question,
            tool_calls=["hitl_proposal"],
            model="hitl-guard",
            latency_ms=latency_ms,
        )
        return {
            "answer": "This action modifies store data. Please review and confirm below before executing.",
            "sql": None,
            "rows": [],
            "pending_action": {
                "requires_confirmation": True,
                "action_type": "admin_mutation_review",
                "summary": question.strip(),
            },
        }

    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_readonly_sql",
                "description": f"Run a read-only PostgreSQL SELECT query scoped to %(store_id)s.\n{SCHEMA_HINT}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sql": {
                            "type": "string",
                            "description": 'Valid PostgreSQL SELECT query filtering by "storeId" = %(store_id)s',
                        }
                    },
                    "required": ["sql"],
                },
            },
        }
    ]

    executed_sql: str | None = None
    sql_rows: list[dict] = []

    try:
        if settings.groq_api_key:
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are the TradeCorner Store Business Copilot. Use run_readonly_sql to answer the "
                        "store owner's analytics question accurately. Never invent numbers. Do not use raw markdown stars (*)."
                    ),
                },
                {"role": "user", "content": question[:600]},
            ]
            for _ in range(2):
                msg, usage = await chat_completion(messages, tools=tools, temperature=0.1, max_tokens=500)
                in_tok += usage.get("prompt_tokens", 0)
                out_tok += usage.get("completion_tokens", 0)
                if not msg:
                    break
                if msg.get("tool_calls"):
                    messages.append(msg)
                    for tc in msg["tool_calls"]:
                        fn = tc["function"]["name"]
                        args = json.loads(tc["function"].get("arguments") or "{}")
                        tool_calls.append(fn)
                        if fn == "run_readonly_sql" and args.get("sql"):
                            executed_sql = args["sql"]
                            try:
                                sql_rows = await run_readonly_sql(executed_sql, store_id)
                                tool_res = {"rows": sql_rows}
                            except Exception as sql_exc:
                                tool_res = {"error": str(sql_exc)}
                        else:
                            tool_res = {"error": "Unsupported tool"}
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "content": json.dumps(tool_res, default=str),
                            }
                        )
                    continue
                answer = str(msg.get("content") or "").strip()
                latency_ms = int((time.perf_counter() - started) * 1000)
                await log_ai_trace(
                    request_id=request_id,
                    store_id=store_id,
                    user_id=user_id,
                    endpoint="/internal/admin/copilot",
                    user_query=question,
                    tool_calls=tool_calls,
                    model=settings.groq_model,
                    latency_ms=latency_ms,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                )
                return {
                    "answer": answer,
                    "sql": executed_sql,
                    "rows": sql_rows[:10],
                    "pending_action": None,
                }
    except Exception as exc:
        err_msg = str(exc)

    # Deterministic fallback when GROQ_API_KEY is unset or fails
    summary = await _fallback_store_summary(store_id)
    low_list = ", ".join(f"{p['name']} ({p['stock']} left)" for p in summary.get("low_stock", [])) or "None"
    answer = (
        f"Store Summary: ₹{summary.get('total_revenue', 0):,.2f} revenue across "
        f"{summary.get('total_orders', 0)} orders. "
        f"Pending dispatch: {summary.get('pending_dispatch', 0)}, "
        f"Return requests: {summary.get('return_requests', 0)}. "
        f"Low stock (<=5): {low_list}."
    )
    latency_ms = int((time.perf_counter() - started) * 1000)
    await log_ai_trace(
        request_id=request_id,
        store_id=store_id,
        user_id=user_id,
        endpoint="/internal/admin/copilot",
        user_query=question,
        tool_calls=tool_calls or ["fallback_store_summary"],
        model="sql-fallback",
        latency_ms=latency_ms,
        error=err_msg,
    )
    return {
        "answer": answer,
        "sql": None,
        "rows": summary.get("low_stock", []),
        "pending_action": None,
    }
