"""FastAPI app: wires repositories, the LangGraph graph (in-memory checkpointer) and the runner.

Everything lives in memory, so resumes and runs are lost when the server restarts. Generated
files stay in ./artifacts.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langgraph.checkpoint.memory import InMemorySaver

from app.config import get_settings
from app.controllers import (
    health_controller,
    page_controller,
    resume_controller,
    run_controller,
)
from app.controllers.errors import install_error_handlers
from app.controllers.rate_limit import RateLimiter
from app.deps import AgentDeps, gemini_chat
from app.graph import compile_graph, make_serializer
from app.log import configure_logging, get_logger
from app.repositories.artifact_repository import ArtifactRepository
from app.repositories.event_repository import EventRepository
from app.repositories.resume_repository import ResumeRepository
from app.repositories.run_repository import RunRepository
from app.runner import Runner
from app.web_search import MemoryCache, TavilySearch


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)

    app.state.resumes = ResumeRepository()
    app.state.runs = RunRepository()
    app.state.artifacts = ArtifactRepository(settings.artifacts_dir)
    app.state.events = EventRepository()
    app.state.rate_limiter = RateLimiter(settings.runs_per_minute)

    tavily_key = settings.tavily_api_key.get_secret_value()
    app.state.deps = AgentDeps(
        settings=settings,
        chat=gemini_chat(settings),
        load_resume=app.state.resumes.get,
        artifacts=app.state.artifacts,
        web_search=TavilySearch(tavily_key, MemoryCache()) if tavily_key else None,
    )
    graph = compile_graph(app.state.deps, InMemorySaver(serde=make_serializer()))
    app.state.runner = Runner(graph, app.state.runs, app.state.events)
    get_logger("app").info("startup")
    try:
        yield
    finally:
        await app.state.runner.shutdown()


def create_app() -> FastAPI:
    app = FastAPI(title="Resume Tailor Agent", version="0.1.0", lifespan=lifespan)
    install_error_handlers(app)
    app.include_router(page_controller.router)
    app.include_router(health_controller.router)
    app.include_router(resume_controller.router)
    app.include_router(run_controller.router)
    return app


app = create_app()
