import pytest

from app.config import Settings


def test_api_keys_are_comma_separated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEYS", "a, b ,,c")
    assert Settings(_env_file=None).api_keys == ["a", "b", "c"]  # type: ignore[call-arg]


def test_defaults_match_prd(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "MAX_REVISIONS",
        "ATS_THRESHOLD",
        "MAX_TOOL_CALLS",
        "WRITER_MODEL",
        "CRITIC_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.max_revisions == 3
    assert s.ats_threshold == 0.75
    assert s.max_tool_calls == 12
    assert s.writer_model == "gemini-2.5-flash"
    assert s.critic_model == "gemini-2.5-flash"


def test_secrets_are_not_printed() -> None:
    s = Settings(_env_file=None, google_api_key="super-secret")  # type: ignore[call-arg]
    assert "super-secret" not in repr(s)


def test_sync_database_url() -> None:
    s = Settings(_env_file=None, database_url="postgresql+asyncpg://u:p@h:5432/d")  # type: ignore[call-arg]
    assert s.sync_database_url == "postgresql://u:p@h:5432/d"
