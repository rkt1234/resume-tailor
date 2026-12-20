"""FastAPI app. The lifespan opens the DB pool, Redis and the LangGraph Postgres checkpointer
(running `checkpointer.setup()`), compiles the graph and creates the background runner.
"""

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.deps import AgentDeps, gemini_chat
from app.agent.graph import compile_graph, make_serializer
from app.agent.schemas import MasterResume
from app.agent.web_search import TavilySearch
from app.api import health, resumes, runs
from app.api.errors import install_error_handlers
from app.config import get_settings
from app.db.models import ResumeRow
from app.db.session import make_engine, make_session_factory
from app.log import configure_logging, get_logger
from app.runner import Runner
from app.storage import make_storage


def resume_loader(
    sessions: async_sessionmaker[AsyncSession],
) -> Callable[[str], Awaitable[MasterResume | None]]:
    async def load(resume_id: str) -> MasterResume | None:
        async with sessions() as session:
            row = await session.get(ResumeRow, uuid.UUID(resume_id))
            return MasterResume.model_validate(row.data) if row else None

    return load


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    log = get_logger("app")

    async with AsyncExitStack() as stack:
        app.state.engine = make_engine(settings.database_url)
        stack.push_async_callback(app.state.engine.dispose)
        app.state.sessions = make_session_factory(app.state.engine)
        app.state.redis = Redis.from_url(settings.redis_url, decode_responses=True)
        stack.push_async_callback(app.state.redis.aclose)
        app.state.storage = make_storage(settings)

        checkpointer = await stack.enter_async_context(
            AsyncPostgresSaver.from_conn_string(settings.sync_database_url, serde=make_serializer())
        )
        await checkpointer.setup()

        app.state.deps = AgentDeps(
            settings=settings,
            chat=gemini_chat(settings),
            load_resume=resume_loader(app.state.sessions),
            storage=app.state.storage,
            web_search=TavilySearch(settings.tavily_api_key.get_secret_value(), app.state.redis)
            if settings.tavily_api_key.get_secret_value()
            else None,
        )
        app.state.graph = compile_graph(app.state.deps, checkpointer)
        app.state.runner = Runner(app.state.graph, app.state.sessions, app.state.storage)
        log.info("startup", storage_backend=settings.storage_backend)
        try:
            yield
        finally:
            await app.state.runner.shutdown()
            log.info("shutdown")


def create_app() -> FastAPI:
    app = FastAPI(title="Resume Tailor Agent", version="0.1.0", lifespan=lifespan)
    install_error_handlers(app)
    app.include_router(health.router)
    app.include_router(resumes.router)
    app.include_router(runs.router)
    return app


app = create_app()
