"""Application settings, loaded from environment variables and `.env` by pydantic-settings."""

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    google_api_key: SecretStr = SecretStr("")
    tavily_api_key: SecretStr = SecretStr("")
    database_url: str = "postgresql+asyncpg://app:app@localhost:5432/tailor"
    redis_url: str = "redis://localhost:6379/0"
    # NoDecode: read "a,b" as a plain string so the validator below can split it.
    api_keys: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["dev-key-1"])

    writer_model: str = "gemini-2.5-flash"
    # PRD default was gemini-2.5-pro; it is closed to new API users (checked 2026-12-20).
    critic_model: str = "gemini-2.5-flash"
    max_revisions: int = 3
    ats_threshold: float = 0.75
    max_tool_calls: int = 12

    storage_backend: Literal["local", "s3"] = "local"
    s3_bucket: str = ""
    artifacts_dir: str = "artifacts"
    langsmith_api_key: SecretStr = SecretStr("")

    log_level: str = "INFO"

    @field_validator("api_keys", mode="before")
    @classmethod
    def split_api_keys(cls, value: object) -> object:
        """`API_KEYS=key1,key2` -> ["key1", "key2"]."""
        if isinstance(value, str):
            return [key.strip() for key in value.split(",") if key.strip()]
        return value

    @property
    def sync_database_url(self) -> str:
        """Plain `postgresql://` URL for libraries that don't take the SQLAlchemy driver prefix."""
        return self.database_url.replace("postgresql+asyncpg://", "postgresql://", 1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
