"""FastAPI app. The lifespan opens the DB pool and Redis client and closes them on shutdown.

Later phases add the LangGraph checkpointer (`checkpointer.setup()`) here as well.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from redis.asyncio import Redis

from app.api import health, resumes
from app.api.errors import install_error_handlers
from app.config import get_settings
from app.db.session import make_engine, make_session_factory
from app.log import configure_logging, get_logger


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    log = get_logger("app")

    app.state.engine = make_engine(settings.database_url)
    app.state.sessions = make_session_factory(app.state.engine)
    app.state.redis = Redis.from_url(settings.redis_url, decode_responses=True)
    log.info("startup", storage_backend=settings.storage_backend)
    try:
        yield
    finally:
        await app.state.redis.aclose()
        await app.state.engine.dispose()
        log.info("shutdown")


def create_app() -> FastAPI:
    app = FastAPI(title="Resume Tailor Agent", version="0.1.0", lifespan=lifespan)
    install_error_handlers(app)
    app.include_router(health.router)
    app.include_router(resumes.router)
    return app


app = create_app()
