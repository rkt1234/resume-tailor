"""Model factory. Every LLM call in the app gets its chat model from here.

Retries with tenacity and per-node usage logging are added in Phase 7.
"""

from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import Settings


class LLMNotConfiguredError(RuntimeError):
    """GOOGLE_API_KEY is missing."""


def make_chat_model(
    settings: Settings, model: str, temperature: float | None = None
) -> ChatGoogleGenerativeAI:
    """A Gemini chat model. `temperature` is only sent when given (Gemini 2.5 Flash uses fixed
    sampling defaults and warns if it is set)."""
    key = settings.google_api_key.get_secret_value()
    if not key:
        raise LLMNotConfiguredError("GOOGLE_API_KEY is not set; add it to .env")
    extra = {} if temperature is None else {"temperature": temperature}
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=key,
        max_retries=0,  # app.retry.with_retries does the retrying
        timeout=60,
        **extra,
    )
