"""Model factory. Every LLM call in the app gets its chat model from here.

Retries with tenacity and per-node usage logging are added in Phase 7.
"""

from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import Settings


class LLMNotConfiguredError(RuntimeError):
    """GOOGLE_API_KEY is missing."""


def make_chat_model(
    settings: Settings, model: str, temperature: float = 0.0
) -> ChatGoogleGenerativeAI:
    key = settings.google_api_key.get_secret_value()
    if not key:
        raise LLMNotConfiguredError("GOOGLE_API_KEY is not set; add it to .env")
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        google_api_key=key,
        max_retries=2,
        timeout=60,
    )
