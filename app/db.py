from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from app.config import get_settings

pool: AsyncConnectionPool | None = None
pgvector_enabled: bool = False


async def init_db_pool() -> None:
    """Open async PostgreSQL connection pool (like pg Pool in Node.js)."""
    global pool, pgvector_enabled
    settings = get_settings()
    pool = AsyncConnectionPool(
        conninfo=settings.database_url,
        min_size=1,
        max_size=10,
        open=False,
        kwargs={"row_factory": dict_row},
    )
    await pool.open()
    await init_ai_tables()


async def close_db_pool() -> None:
    global pool
    if pool is not None:
        await pool.close()
        pool = None


async def init_ai_tables() -> None:
    """Create observability (system_logs, ai_traces) and RAG (rag_documents) tables."""
    global pgvector_enabled
    if pool is None:
        return

    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            # 1. Try enabling pgvector (built-in on Neon; optional locally)
            try:
                await cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                pgvector_enabled = True
            except Exception:
                await conn.rollback()
                pgvector_enabled = False

            # 2. System Logs (written by Node.js + Python for errors & slow queries)
            await cur.execute(
                """
                CREATE TABLE IF NOT EXISTS system_logs (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    request_id TEXT,
                    service TEXT NOT NULL DEFAULT 'node',
                    store_id TEXT,
                    user_id TEXT,
                    method TEXT,
                    path TEXT,
                    status_code INT,
                    duration_ms INT,
                    message TEXT NOT NULL,
                    stack_trace TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                CREATE INDEX IF NOT EXISTS idx_system_logs_created
                    ON system_logs (created_at DESC, status_code);
                """
            )

            # 3. AI Traces (every LLM/RAG/Agent call: latency, tokens, cost, chunks)
            await cur.execute(
                """
                CREATE TABLE IF NOT EXISTS ai_traces (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    request_id TEXT,
                    store_id TEXT,
                    user_id TEXT,
                    endpoint TEXT NOT NULL,
                    user_query TEXT NOT NULL,
                    retrieved_chunk_ids JSONB DEFAULT '[]'::jsonb,
                    tool_calls JSONB DEFAULT '[]'::jsonb,
                    model TEXT,
                    latency_ms INT,
                    input_tokens INT DEFAULT 0,
                    output_tokens INT DEFAULT 0,
                    estimated_cost_usd NUMERIC(10, 6) DEFAULT 0,
                    error TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                CREATE INDEX IF NOT EXISTS idx_ai_traces_store_created
                    ON ai_traces (store_id, created_at DESC);
                """
            )

            # 4. Multi-Tenant RAG Documents (embedding column uses vector(768) when pgvector is available)
            if pgvector_enabled:
                await cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS rag_documents (
                        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        store_id TEXT,
                        doc_type TEXT NOT NULL,
                        source_id TEXT NOT NULL,
                        title TEXT NOT NULL,
                        content TEXT NOT NULL,
                        metadata JSONB DEFAULT '{}'::jsonb,
                        embedding vector(768),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        UNIQUE (store_id, doc_type, source_id)
                    );
                    CREATE INDEX IF NOT EXISTS idx_rag_docs_store
                        ON rag_documents (store_id, doc_type);
                    """
                )
            else:
                await cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS rag_documents (
                        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        store_id TEXT,
                        doc_type TEXT NOT NULL,
                        source_id TEXT NOT NULL,
                        title TEXT NOT NULL,
                        content TEXT NOT NULL,
                        metadata JSONB DEFAULT '{}'::jsonb,
                        embedding DOUBLE PRECISION[],
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        UNIQUE (store_id, doc_type, source_id)
                    );
                    CREATE INDEX IF NOT EXISTS idx_rag_docs_store
                        ON rag_documents (store_id, doc_type);
                    """
                )
        await conn.commit()
    print(f"[DB] init_ai_tables complete (pgvector={pgvector_enabled})")


async def check_db_health() -> dict[str, str | bool]:
    if pool is None:
        return {"connected": False, "pgvector": pgvector_enabled}
    try:
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT 1 AS ok;")
                await cur.fetchone()
        return {"connected": True, "pgvector": pgvector_enabled}
    except Exception as exc:
        return {"connected": False, "pgvector": pgvector_enabled, "error": str(exc)}
