"""A tailoring run as the API sees it, plus the request/response bodies of the runs endpoints."""

import enum
import uuid
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field, HttpUrl, model_validator

from app.models.job import ClarifyAnswer, ClarifyQuestion


class RunStatus(enum.StrEnum):
    queued = "queued"
    running = "running"
    awaiting_input = "awaiting_input"
    completed = "completed"
    failed = "failed"


def _now() -> datetime:
    return datetime.now(UTC)


class RunRecord(BaseModel):
    """One run, kept in memory by RunRepository. `id` is also the LangGraph thread_id."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    resume_id: str
    status: RunStatus = RunStatus.queued
    current_node: str | None = None
    job_title: str | None = None
    company: str | None = None
    error: str | None = None
    artifacts: dict[str, str] = {}  # pdf | tex | report -> file key in ArtifactRepository
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)


class RunCreate(BaseModel):
    resume_id: str
    job_text: str | None = None
    job_url: HttpUrl | None = None

    @model_validator(mode="after")
    def exactly_one_job_source(self) -> "RunCreate":
        if (self.job_text is None) == (self.job_url is None):
            raise ValueError("send exactly one of job_text or job_url")
        return self


class RunAccepted(BaseModel):
    run_id: str
    status: RunStatus


class AnswersBody(BaseModel):
    answers: list[ClarifyAnswer]


class RunView(BaseModel):
    run_id: str
    status: RunStatus
    current_node: str | None
    job_title: str | None
    company: str | None
    error: str | None
    created_at: datetime
    updated_at: datetime
    questions: list[ClarifyQuestion] | None = None  # set while awaiting_input
    report: dict[str, Any] | None = None
