"""Application settings, loaded from environment variables and `.env` by pydantic-settings."""

from functools import lru_cache
from typing import Annotated

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    google_api_key: SecretStr = SecretStr("")
    tavily_api_key: SecretStr = SecretStr("")
    # Empty = no API key needed (local use; docker-compose only listens on 127.0.0.1).
    # NoDecode: read "a,b" as a plain string so the validator below can split it.
    api_keys: Annotated[list[str], NoDecode] = Field(default_factory=list)

    writer_model: str = "gemini-2.5-flash"
    # PRD default was gemini-2.5-pro; it is closed to new API users (checked 2026-12-20).
    critic_model: str = "gemini-2.5-flash"
    max_revisions: int = 3
    ats_threshold: float = 0.75
    max_tool_calls: int = 12
    runs_per_minute: int = 10  # per API key: POST /resumes, /runs, /runs/{id}/retry

    artifacts_dir: str = "artifacts"

    log_level: str = "INFO"

    @field_validator("api_keys", mode="before")
    @classmethod
    def split_api_keys(cls, value: object) -> object:
        """`API_KEYS=key1,key2` -> ["key1", "key2"]."""
        if isinstance(value, str):
            return [key.strip() for key in value.split(",") if key.strip()]
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
