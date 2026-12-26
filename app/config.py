from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed environment configuration (like dotenv + Zod in Node.js)."""

    port: int = 8000
    environment: str = "development"
    ai_internal_secret: str
    database_url: str = "postgresql://localhost:5432/dropcart_v2_db"
    redis_url: str = "redis://localhost:6379"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"
    gemini_api_key: str = ""
    gemini_embed_model: str = "gemini-embedding-001"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    """Cache settings so .env is parsed once on startup."""
    return Settings()
