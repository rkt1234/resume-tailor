"""Everything a node needs from the outside world, passed in when the graph is built.

Tests swap `chat` for a FakeChatModel and `load_resume` for an in-memory lookup, so the graph
runs with no keys, no network and no database.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import httpx
from langchain_core.language_models import BaseChatModel

from app.config import Settings
from app.llm import make_chat_model
from app.models import MasterResume
from app.repositories.artifact_repository import ArtifactRepository

Role = Literal["writer", "critic"]


class WebSearch(Protocol):
    async def search(self, query: str) -> list[dict[str, str]]: ...


@dataclass
class AgentDeps:
    settings: Settings
    chat: Callable[[Role], BaseChatModel]
    load_resume: Callable[[str], Awaitable[MasterResume | None]]
    artifacts: ArtifactRepository
    web_search: WebSearch | None = None  # None -> research is skipped gracefully
    http: Callable[[], httpx.AsyncClient] = lambda: httpx.AsyncClient(
        timeout=10, follow_redirects=True
    )


def gemini_chat(settings: Settings) -> Callable[[Role], BaseChatModel]:
    def chat(role: Role) -> BaseChatModel:
        model = settings.writer_model if role == "writer" else settings.critic_model
        return make_chat_model(settings, model)

    return chat
