import json
import re
from app import db
from app.llm import embed_text

_STOPWORDS = {"what", "the", "and", "how", "does", "are", "for", "can", "you", "with", "this", "that", "from", "your", "where"}

PLATFORM_DOCS = [
    {
        "source_id": "store_creation",
        "title": "How to Create & Launch a TradeCorner Store",
        "content": (
            "Anyone can create and launch an online store on TradeCorner in under 2 minutes: "
            "Click 'Create Your Store Free' on tradecorner.in, sign in or register, enter your store name, "
            "URL slug, and brand color, and start on the 14-Day Free Trial (₹0/month, up to 50 products). "
            "Your storefront goes live immediately with an Admin Portal to add products, connect Razorpay, and manage orders."
        ),
    },
    {
        "source_id": "plans",
        "title": "TradeCorner Pricing Plans & Limits",
        "content": (
            "TradeCorner offers 3 plans with 0% sales commission: "
            "1) 14-Day Free Trial (₹0/month, up to 50 products, up to 2 admin team members, 1 trial store per account). "
            "2) Starter (₹799/month, up to 250 products, up to 5 store admins, Brevo OTP & order emails, FIFO fulfillment). "
            "3) Growth (₹1,999/month, up to 2,000 products, up to 15 staff & admins, custom brand color, priority onboarding)."
        ),
    },
    {
        "source_id": "payments",
        "title": "Razorpay Direct Payouts & COD",
        "content": (
            "TradeCorner charges 0% commission on merchant orders. Store owners connect their own Razorpay Key ID & Secret "
            "in Store Admin -> Settings so customer UPI, Card, and NetBanking payments go directly to the merchant's bank account. "
            "If Razorpay keys are not added, Cash on Delivery (COD) works out of the box."
        ),
    },
    {
        "source_id": "delivery_and_rider",
        "title": "Local Pincodes, All-India Courier & Magic Rider Link",
        "content": (
            "Merchants can set delivery coverage to All India (with courier name, AWB, and tracking URL) or Local Pincodes Only. "
            "For local delivery, Admin clicks Dispatch -> Local Rider to generate a WhatsApp-ready Magic Rider Link and a 4-digit "
            "customer Delivery PIN. When the rider enters the PIN, the order automatically marks DELIVERED and COD payment COMPLETED."
        ),
    },
    {
        "source_id": "deactivation_and_returns",
        "title": "Store Deactivation, Pausing & 7-Day Returns",
        "content": (
            "To pause or deactivate a store, contact TradeCorner Support via Email Support. Paused/suspended stores show "
            "Store Unavailable to buyers while preserving all existing products, orders, and customer records so they can be "
            "reactivated anytime. Delivered orders support a 7-day 2-step return pickup workflow before releasing Razorpay refunds."
        ),
    },
]


def _format_vector_literal(vec: list[float] | None) -> str | None:
    if not vec:
        return None
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


async def _upsert_rag_doc(
    *,
    store_key: str,
    doc_type: str,
    source_id: str,
    title: str,
    content: str,
    metadata: dict | None = None,
) -> None:
    if db.pool is None:
        return

    embedding = await embed_text(f"{title}\n{content}")
    vec_literal = _format_vector_literal(embedding)

    async with db.pool.connection() as conn:
        async with conn.cursor() as cur:
            if db.pgvector_enabled:
                await cur.execute(
                    """
                    INSERT INTO rag_documents (store_id, doc_type, source_id, title, content, metadata, embedding, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::vector, NOW())
                    ON CONFLICT (store_id, doc_type, source_id)
                    DO UPDATE SET
                        title = EXCLUDED.title,
                        content = EXCLUDED.content,
                        metadata = EXCLUDED.metadata,
                        embedding = COALESCE(EXCLUDED.embedding, rag_documents.embedding),
                        updated_at = NOW();
                    """,
                    (store_key, doc_type, source_id, title, content, json.dumps(metadata or {}), vec_literal),
                )
            else:
                await cur.execute(
                    """
                    INSERT INTO rag_documents (store_id, doc_type, source_id, title, content, metadata, embedding, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, NOW())
                    ON CONFLICT (store_id, doc_type, source_id)
                    DO UPDATE SET
                        title = EXCLUDED.title,
                        content = EXCLUDED.content,
                        metadata = EXCLUDED.metadata,
                        embedding = COALESCE(EXCLUDED.embedding, rag_documents.embedding),
                        updated_at = NOW();
                    """,
                    (store_key, doc_type, source_id, title, content, json.dumps(metadata or {}), embedding),
                )
        await conn.commit()


async def sync_platform_knowledge() -> int:
    """Index TradeCorner platform docs under store_id = 'platform'."""
    for doc in PLATFORM_DOCS:
        await _upsert_rag_doc(
            store_key="platform",
            doc_type="platform_doc",
            source_id=doc["source_id"],
            title=doc["title"],
            content=doc["content"],
        )
    return len(PLATFORM_DOCS)


async def sync_store_knowledge(store_id: str) -> dict[str, int]:
    """Index a specific store's StoreConfig policies and active Products into rag_documents."""
    if db.pool is None:
        return {"policies": 0, "products": 0}

    async with db.pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT s.name, s.slug, c."deliveryMode", c."serviceablePincodes",
                       c."estimatedDeliveryText", c."freeShippingThreshold",
                       c."standardShippingFee", c."returnDays", c."supportEmail", c."supportPhone"
                FROM "Store" s
                LEFT JOIN "StoreConfig" c ON c."storeId" = s.id
                WHERE s.id = %s;
                """,
                (store_id,),
            )
            store_row = await cur.fetchone()

            await cur.execute(
                """
                SELECT id, name, brand, category, price, stock, description, highlights, specifications
                FROM "Product"
                WHERE "storeId" = %s AND "isActive" = true;
                """,
                (store_id,),
            )
            products = await cur.fetchall()

    if not store_row:
        return {"policies": 0, "products": 0}

    policy_text = (
        f"Store: {store_row['name']} (/{store_row['slug']}). "
        f"Delivery Mode: {store_row.get('deliveryMode') or 'ALL_INDIA'}. "
        f"Serviceable Pincodes: {store_row.get('serviceablePincodes') or 'All India'}. "
        f"Estimated Delivery: {store_row.get('estimatedDeliveryText') or '3-5 business days'}. "
        f"Shipping Fee: ₹{store_row.get('standardShippingFee') or 50} "
        f"(Free above ₹{store_row.get('freeShippingThreshold') or 499}). "
        f"Return Window: {store_row.get('returnDays') or 7} days. "
        f"Support: {store_row.get('supportEmail') or 'N/A'} {store_row.get('supportPhone') or ''}."
    )

    await _upsert_rag_doc(
        store_key=store_id,
        doc_type="store_policy",
        source_id="policy",
        title=f"{store_row['name']} Delivery & Return Policy",
        content=policy_text,
        metadata={"store_slug": store_row["slug"]},
    )

    for p in products:
        highlights = ", ".join(p.get("highlights") or [])
        specs = json.dumps(p.get("specifications") or {})
        prod_text = (
            f"Product: {p['name']}. Brand: {p.get('brand') or 'Generic'}. "
            f"Category: {p['category']}. Price: ₹{p['price']}. "
            f"Stock: {p['stock']} units available. "
            f"Description: {p.get('description') or ''}. "
            f"Highlights: {highlights}. Specs: {specs}."
        )
        await _upsert_rag_doc(
            store_key=store_id,
            doc_type="product",
            source_id=p["id"],
            title=p["name"],
            content=prod_text,
            metadata={"product_id": p["id"], "price": float(p["price"]), "stock": p["stock"], "category": p["category"]},
        )

    return {"policies": 1, "products": len(products)}


async def retrieve_relevant_chunks(
    query: str,
    store_id: str | None = None,
    limit: int = 5,
) -> list[dict]:
    """
    Multi-tenant RAG retrieval: strictly filtered by `WHERE store_id = %s`.
    Uses pgvector cosine similarity when embeddings exist, with SQL ILIKE fallback.
    """
    if db.pool is None:
        return []

    store_key = store_id or "platform"
    query_vec = await embed_text(query)

    async with db.pool.connection() as conn:
        async with conn.cursor() as cur:
            # Self-heal if rag_documents was not yet initialized (e.g. fresh/reset DB)
            await cur.execute("SELECT to_regclass('public.rag_documents') AS tbl;")
            tbl_row = await cur.fetchone()
            if not tbl_row or not tbl_row.get("tbl"):
                await db.init_ai_tables()

            # Auto-sync once if this tenant/platform has 0 indexed chunks yet
            await cur.execute("SELECT COUNT(*) AS cnt FROM rag_documents WHERE store_id = %s;", (store_key,))
            cnt_row = await cur.fetchone()
            if not cnt_row or (cnt_row.get("cnt") or 0) == 0:
                if store_id is None:
                    await sync_platform_knowledge()
                else:
                    await sync_store_knowledge(store_id)
            if db.pgvector_enabled and query_vec:
                vec_literal = _format_vector_literal(query_vec)
                await cur.execute(
                    """
                    SELECT id::text, doc_type, source_id, title, content, metadata,
                           1 - (embedding <=> %s::vector) AS score
                    FROM rag_documents
                    WHERE store_id = %s AND embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;
                    """,
                    (vec_literal, store_key, vec_literal, limit),
                )
                rows = await cur.fetchall()
                if rows:
                    return [dict(r) for r in rows]

            # Keyword fallback when GEMINI_API_KEY is not set or docs aren't embedded yet
            words = [
                w for w in re.findall(r"[a-z0-9]+", query.lower())
                if len(w) >= 3 and w not in _STOPWORDS
            ][:6]
            if words:
                like_clauses = " OR ".join(["(title ILIKE %s OR content ILIKE %s)"] * len(words))
                score_expr = " + ".join(["(CASE WHEN title ILIKE %s OR content ILIKE %s THEN 1 ELSE 0 END)"] * len(words))
                score_params: list = []
                filter_params: list = []
                for w in words:
                    pat = f"%{w}%"
                    score_params.extend([pat, pat])
                    filter_params.extend([pat, pat])
                params: list = [*score_params, store_key, *filter_params, limit]
                await cur.execute(
                    f"""
                    SELECT id::text, doc_type, source_id, title, content, metadata,
                           ({score_expr})::float / {len(words)} AS score
                    FROM rag_documents
                    WHERE store_id = %s AND ({like_clauses})
                    ORDER BY score DESC, updated_at DESC
                    LIMIT %s;
                    """,
                    tuple(params),
                )
                rows = await cur.fetchall()
                if rows:
                    return [dict(r) for r in rows]

            # Final fallback: return top docs for this store/platform
            await cur.execute(
                """
                SELECT id::text, doc_type, source_id, title, content, metadata, 0.1 AS score
                FROM rag_documents
                WHERE store_id = %s
                ORDER BY updated_at DESC
                LIMIT %s;
                """,
                (store_key, limit),
            )
            return [dict(r) for r in await cur.fetchall()]
