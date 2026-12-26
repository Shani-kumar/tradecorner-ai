import re
import time
from app import db
from app.config import get_settings
from app.llm import chat_completion
from app.rag import retrieve_relevant_chunks
from app.traces import log_ai_trace


async def _get_customer_orders(store_id: str, user_id: str | None) -> list[dict]:
    if not user_id or db.pool is None:
        return []
    async with db.pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id, status, "paymentMethod", "paymentStatus", "totalAmount"::float,
                       "deliveryOtp", "courierName", "trackingNumber", "createdAt"
                FROM "Order"
                WHERE "storeId" = %s AND "userId" = %s
                ORDER BY "createdAt" DESC
                LIMIT 5;
                """,
                (store_id, user_id),
            )
            return [dict(r) for r in await cur.fetchall()]


async def run_customer_support(
    *,
    message: str,
    history: list[dict] | None = None,
    store_id: str | None = None,
    user_id: str | None = None,
    request_id: str | None = None,
) -> dict:
    """Multi-tenant RAG Customer Support + Live Order lookup + Escalation signal."""
    started = time.perf_counter()
    settings = get_settings()
    chunks = await retrieve_relevant_chunks(message, store_id=store_id, limit=5)
    chunk_ids = [c["id"] for c in chunks]
    orders: list[dict] = []

    if store_id and re.search(r"\b(order|track|pin|status|refund|cancel|delivery)\b", message, re.I):
        orders = await _get_customer_orders(store_id, user_id)

    products = [
        {
            "id": c["source_id"],
            "name": c["title"],
            "price": (c.get("metadata") or {}).get("price", 0),
            "stock": (c.get("metadata") or {}).get("stock", 0),
            "category": (c.get("metadata") or {}).get("category", ""),
            "inStock": ((c.get("metadata") or {}).get("stock", 0) or 0) > 0,
        }
        for c in chunks
        if c.get("doc_type") == "product"
    ][:4]

    context_text = "\n\n".join(f"[{c['doc_type']}] {c['title']}: {c['content']}" for c in chunks)
    if orders:
        order_lines = "\n".join(
            f"Order #{o['id'][-8:].upper()}: status={o['status']}, total=₹{o['totalAmount']}, "
            f"payment={o['paymentMethod']} ({o['paymentStatus']}), "
            f"PIN={o.get('deliveryOtp') or 'N/A'}, tracking={o.get('trackingNumber') or 'N/A'}"
            for o in orders
        )
        context_text += f"\n\n[customer_orders]\n{order_lines}"

    in_tok = 0
    out_tok = 0
    err_msg: str | None = None
    reply: str | None = None

    if settings.groq_api_key:
        try:
            sys_prompt = (
                "You are the helpful TradeCorner Support Assistant. "
                "Answer ONLY using the retrieved store/platform context below. "
                "If the answer is not in the context, say you do not have that exact detail and suggest clicking Email Human Support. "
                "Do not use markdown stars (*) or headings (#).\n\n"
                f"RETRIEVED CONTEXT:\n{context_text or 'No matching records found.'}"
            )
            msgs = [{"role": "system", "content": sys_prompt}]
            for h in (history or [])[-4:]:
                if h.get("role") in ("user", "assistant") and h.get("content"):
                    msgs.append({"role": h["role"], "content": str(h["content"])[:500]})
            msgs.append({"role": "user", "content": message[:600]})

            msg, usage = await chat_completion(msgs, temperature=0.2, max_tokens=400)
            in_tok = usage.get("prompt_tokens", 0)
            out_tok = usage.get("completion_tokens", 0)
            if msg and msg.get("content"):
                reply = str(msg["content"]).strip()
        except Exception as exc:
            err_msg = str(exc)

    if not reply:
        if orders:
            o = orders[0]
            reply = (
                f"Your latest order #{o['id'][-8:].upper()} (₹{o['totalAmount']}) is {o['status']} "
                f"({o['paymentMethod']} · {o['paymentStatus']})."
                + (f" Delivery PIN: {o['deliveryOtp']}." if o.get("deliveryOtp") and o["status"] == "SHIPPED" else "")
            )
        elif chunks:
            reply = chunks[0]["content"]
        else:
            reply = "I don't have that exact detail right now. Please click Email Human Support so our team can assist you."

    suggest_escalate = bool(
        re.search(r"\b(human|agent|email|contact|deactivate|pause|complaint|damaged)\b", message, re.I)
        or not chunks
    )

    latency_ms = int((time.perf_counter() - started) * 1000)
    await log_ai_trace(
        request_id=request_id,
        store_id=store_id,
        user_id=user_id,
        endpoint="/internal/support",
        user_query=message,
        retrieved_chunk_ids=chunk_ids,
        tool_calls=["rag_search"] + (["customer_orders"] if orders else []),
        model=settings.groq_model if settings.groq_api_key and not err_msg else "rag-fallback",
        latency_ms=latency_ms,
        input_tokens=in_tok,
        output_tokens=out_tok,
        error=err_msg,
    )

    return {
        "reply": reply,
        "tools_used": ["rag_search"] + (["customer_orders"] if orders else []),
        "products": products,
        "suggest_escalate": suggest_escalate,
    }
