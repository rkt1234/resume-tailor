"""Everything a node needs from the outside world, passed in when the graph is built.

Tests swap `chat` for a FakeChatModel and `load_resume` for an in-memory lookup, so the graph
runs with no keys, no network and no database.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

import httpx
from langchain_core.language_models import BaseChatModel

from app.agent.llm import make_chat_model
from app.agent.schemas import MasterResume
from app.config import Settings
from app.storage import Storage

Role = Literal["writer", "critic"]


@dataclass
class AgentDeps:
    settings: Settings
    chat: Callable[[Role], BaseChatModel]
    load_resume: Callable[[str], Awaitable[MasterResume | None]]
    storage: Storage
    http: Callable[[], httpx.AsyncClient] = lambda: httpx.AsyncClient(
        timeout=10, follow_redirects=True
    )


def gemini_chat(settings: Settings) -> Callable[[Role], BaseChatModel]:
    def chat(role: Role) -> BaseChatModel:
        model = settings.writer_model if role == "writer" else settings.critic_model
        return make_chat_model(settings, model)

    return chat
