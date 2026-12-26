import asyncio
import httpx
from google import genai
from google.genai import types
from app.config import get_settings

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

_genai_client: genai.Client | None = None


def _get_genai_client() -> genai.Client | None:
    global _genai_client
    settings = get_settings()
    if not settings.gemini_api_key:
        return None
    if _genai_client is None:
        _genai_client = genai.Client(api_key=settings.gemini_api_key)
    return _genai_client


async def embed_text(text: str) -> list[float] | None:
    """
    Generate a 768-dim vector embedding using Gemini (`gemini-embedding-001`).
    Returns None if GEMINI_API_KEY is not configured so SQL fallback works cleanly.
    """
    client = _get_genai_client()
    if client is None or not text.strip():
        return None

    settings = get_settings()

    def _call() -> list[float]:
        res = client.models.embed_content(
            model=settings.gemini_embed_model,
            contents=text[:4000],
            config=types.EmbedContentConfig(output_dimensionality=768),
        )
        return list(res.embeddings[0].values)

    try:
        return await asyncio.to_thread(_call)
    except Exception:
        return None


async def chat_completion(
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.2,
    max_tokens: int = 500,
) -> tuple[dict | None, dict]:
    """Call Groq OpenAI-compatible chat completions API via async httpx."""
    settings = get_settings()
    if not settings.groq_api_key:
        return None, {"prompt_tokens": 0, "completion_tokens": 0}

    payload: dict = {
        "model": settings.groq_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(
            GROQ_API_URL,
            headers={
                "Authorization": f"Bearer {settings.groq_api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()

    message = data.get("choices", [{}])[0].get("message")
    usage = data.get("usage") or {"prompt_tokens": 0, "completion_tokens": 0}
    return message, usage
