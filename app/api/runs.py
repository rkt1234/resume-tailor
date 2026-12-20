"""Runs API: start a tailoring run, poll it, download the PDF / TeX."""

import json
import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response
from pydantic import BaseModel, HttpUrl, model_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.nodes.load_inputs import JobTextError, validate_job_text
from app.api.deps import require_api_key
from app.api.errors import ApiError
from app.api.resumes import get_session
from app.db.models import ArtifactKind, ResumeRow, RunArtifactRow, RunRow, RunStatus
from app.runner import Runner

router = APIRouter(prefix="/runs", tags=["runs"], dependencies=[Depends(require_api_key)])


class RunCreate(BaseModel):
    resume_id: uuid.UUID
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


class RunView(BaseModel):
    run_id: str
    status: RunStatus
    current_node: str | None
    job_title: str | None
    company: str | None
    error: str | None
    created_at: datetime
    updated_at: datetime
    report: dict[str, Any] | None = None


def get_runner(request: Request) -> Runner:
    runner: Runner = request.app.state.runner
    return runner


def _uuid(run_id: str) -> uuid.UUID:
    try:
        return uuid.UUID(run_id)
    except ValueError as exc:
        raise ApiError(404, "not_found", "run not found") from exc


async def _get_run(session: AsyncSession, run_id: str) -> RunRow:
    row = await session.get(RunRow, _uuid(run_id))
    if row is None:
        raise ApiError(404, "not_found", "run not found")
    return row


async def _artifact(session: AsyncSession, run: RunRow, kind: ArtifactKind) -> RunArtifactRow:
    if run.status != RunStatus.completed:
        raise ApiError(
            404, "not_ready", f"run is {run.status.value}; the {kind.value} is not ready"
        )
    row = await session.scalar(
        select(RunArtifactRow).where(RunArtifactRow.run_id == run.id, RunArtifactRow.kind == kind)
    )
    if row is None:
        raise ApiError(404, "not_found", f"no {kind.value} for this run")
    return row


@router.post("", status_code=202, response_model=RunAccepted)
async def create_run(
    body: RunCreate,
    session: AsyncSession = Depends(get_session),
    runner: Runner = Depends(get_runner),
) -> RunAccepted:
    job_text = None
    if body.job_text is not None:
        try:
            job_text = validate_job_text(body.job_text)
        except JobTextError as exc:
            raise ApiError(422, "invalid_job_text", str(exc)) from exc
    if await session.get(ResumeRow, body.resume_id) is None:
        raise ApiError(404, "not_found", "resume not found")

    run = RunRow(resume_id=body.resume_id, status=RunStatus.queued)
    session.add(run)
    await session.commit()
    run_id = str(run.id)
    runner.start(
        run_id,
        {
            "run_id": run_id,
            "resume_id": str(body.resume_id),
            "job_text": job_text or "",
            "job_url": str(body.job_url) if body.job_url else None,
        },
    )
    return RunAccepted(run_id=run_id, status=RunStatus.queued)


@router.get("/{run_id}", response_model=RunView)
async def get_run(
    run_id: str, request: Request, session: AsyncSession = Depends(get_session)
) -> RunView:
    run = await _get_run(session, run_id)
    report = None
    if run.status == RunStatus.completed:
        art = await session.scalar(
            select(RunArtifactRow).where(
                RunArtifactRow.run_id == run.id, RunArtifactRow.kind == ArtifactKind.report
            )
        )
        data = request.app.state.storage.get(art.storage_key) if art else None
        report = json.loads(data) if data else None
    return RunView(
        run_id=str(run.id),
        status=run.status,
        current_node=run.current_node,
        job_title=run.job_title,
        company=run.company,
        error=run.error,
        created_at=run.created_at,
        updated_at=run.updated_at,
        report=report,
    )


async def _download(
    request: Request, session: AsyncSession, run_id: str, kind: ArtifactKind
) -> bytes:
    run = await _get_run(session, run_id)
    art = await _artifact(session, run, kind)
    data: bytes | None = request.app.state.storage.get(art.storage_key)
    if data is None:
        raise ApiError(404, "not_found", f"{kind.value} file is missing from storage")
    return data


@router.get("/{run_id}/pdf")
async def get_pdf(
    run_id: str, request: Request, session: AsyncSession = Depends(get_session)
) -> Response:
    data = await _download(request, session, run_id, ArtifactKind.pdf)
    headers = {"Content-Disposition": f'attachment; filename="resume-{run_id[:8]}.pdf"'}
    return Response(data, media_type="application/pdf", headers=headers)


@router.get("/{run_id}/tex")
async def get_tex(
    run_id: str, request: Request, session: AsyncSession = Depends(get_session)
) -> Response:
    data = await _download(request, session, run_id, ArtifactKind.tex)
    return Response(data, media_type="text/plain; charset=utf-8")
