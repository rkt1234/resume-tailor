"""Runs API: start a tailoring run, poll it, answer its questions, download the PDF / TeX."""

import json

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response

from app.controllers.auth import require_api_key
from app.controllers.errors import ApiError
from app.controllers.resume_controller import get_resumes
from app.models import (
    AnswersBody,
    ClarifyAnswer,
    ClarifyQuestion,
    RunAccepted,
    RunCreate,
    RunRecord,
    RunStatus,
    RunView,
)
from app.nodes import JobTextError, validate_job_text
from app.repositories.artifact_repository import ArtifactRepository
from app.repositories.resume_repository import ResumeRepository
from app.repositories.run_repository import RunRepository
from app.runner import Runner

router = APIRouter(prefix="/runs", tags=["runs"], dependencies=[Depends(require_api_key)])


def get_runs(request: Request) -> RunRepository:
    repo: RunRepository = request.app.state.runs
    return repo


def get_artifacts(request: Request) -> ArtifactRepository:
    repo: ArtifactRepository = request.app.state.artifacts
    return repo


def get_runner(request: Request) -> Runner:
    runner: Runner = request.app.state.runner
    return runner


async def _get_run(runs: RunRepository, run_id: str) -> RunRecord:
    run = await runs.get(run_id)
    if run is None:
        raise ApiError(404, "not_found", "run not found")
    return run


def _artifact(run: RunRecord, artifacts: ArtifactRepository, kind: str) -> bytes:
    if run.status != RunStatus.completed:
        raise ApiError(404, "not_ready", f"run is {run.status.value}; the {kind} is not ready")
    data = artifacts.get(run.artifacts[kind]) if kind in run.artifacts else None
    if data is None:
        raise ApiError(404, "not_found", f"no {kind} for this run")
    return data


def check_answers(questions: list[ClarifyQuestion], answers: list[ClarifyAnswer]) -> None:
    """Every question answered exactly once, and every `yes` carries evidence."""
    expected = {q.id for q in questions}
    given = [a.question_id for a in answers]
    if len(given) != len(set(given)):
        raise ApiError(422, "invalid_answers", "each question may be answered only once")
    missing = sorted(expected - set(given))
    unknown = sorted(set(given) - expected)
    if missing or unknown:
        parts = []
        if missing:
            parts.append(f"missing answers for {', '.join(missing)}")
        if unknown:
            parts.append(f"unknown question ids {', '.join(unknown)}")
        raise ApiError(422, "invalid_answers", "; ".join(parts))
    for a in answers:
        if a.answer == "yes" and not (a.evidence or "").strip():
            raise ApiError(
                422, "invalid_answers", f"answer 'yes' to {a.question_id} needs evidence"
            )


@router.post("", status_code=202, response_model=RunAccepted)
async def create_run(
    body: RunCreate,
    resumes: ResumeRepository = Depends(get_resumes),
    runs: RunRepository = Depends(get_runs),
    runner: Runner = Depends(get_runner),
) -> RunAccepted:
    job_text = None
    if body.job_text is not None:
        try:
            job_text = validate_job_text(body.job_text)
        except JobTextError as exc:
            raise ApiError(422, "invalid_job_text", str(exc)) from exc
    if await resumes.get(body.resume_id) is None:
        raise ApiError(404, "not_found", "resume not found")

    run = await runs.create(body.resume_id)
    runner.start(
        run.id,
        {
            "run_id": run.id,
            "resume_id": body.resume_id,
            "job_text": job_text or "",
            "job_url": str(body.job_url) if body.job_url else None,
        },
    )
    return RunAccepted(run_id=run.id, status=RunStatus.queued)


@router.get("/{run_id}", response_model=RunView)
async def get_run(
    run_id: str,
    runs: RunRepository = Depends(get_runs),
    artifacts: ArtifactRepository = Depends(get_artifacts),
    runner: Runner = Depends(get_runner),
) -> RunView:
    run = await _get_run(runs, run_id)
    questions = None
    if run.status == RunStatus.awaiting_input:
        pending = await runner.pending_questions(run.id)
        questions = [ClarifyQuestion.model_validate(q) for q in pending]
    report = None
    if run.status == RunStatus.completed and "report" in run.artifacts:
        data = artifacts.get(run.artifacts["report"])
        report = json.loads(data) if data else None
    return RunView(
        run_id=run.id,
        status=run.status,
        current_node=run.current_node,
        job_title=run.job_title,
        company=run.company,
        error=run.error,
        created_at=run.created_at,
        updated_at=run.updated_at,
        questions=questions,
        report=report,
    )


@router.post("/{run_id}/answers", status_code=202, response_model=RunAccepted)
async def answer_run(
    run_id: str,
    body: AnswersBody,
    runs: RunRepository = Depends(get_runs),
    runner: Runner = Depends(get_runner),
) -> RunAccepted:
    """Resume a run paused at clarify_gaps. 409 unless the run is awaiting_input."""
    run = await _get_run(runs, run_id)
    if run.status != RunStatus.awaiting_input:
        raise ApiError(409, "not_awaiting_input", f"run is {run.status.value}")
    questions = [ClarifyQuestion.model_validate(q) for q in await runner.pending_questions(run_id)]
    check_answers(questions, body.answers)
    if not await runs.claim_for_answers(run_id):  # a second, concurrent answer loses here
        raise ApiError(409, "not_awaiting_input", "answers were already applied")
    runner.resume(run_id, [a.model_dump() for a in body.answers])
    return RunAccepted(run_id=run_id, status=RunStatus.running)


@router.get("/{run_id}/pdf")
async def get_pdf(
    run_id: str,
    runs: RunRepository = Depends(get_runs),
    artifacts: ArtifactRepository = Depends(get_artifacts),
) -> Response:
    data = _artifact(await _get_run(runs, run_id), artifacts, "pdf")
    headers = {"Content-Disposition": f'attachment; filename="resume-{run_id[:8]}.pdf"'}
    return Response(data, media_type="application/pdf", headers=headers)


@router.get("/{run_id}/tex")
async def get_tex(
    run_id: str,
    runs: RunRepository = Depends(get_runs),
    artifacts: ArtifactRepository = Depends(get_artifacts),
) -> Response:
    data = _artifact(await _get_run(runs, run_id), artifacts, "tex")
    return Response(data, media_type="text/plain; charset=utf-8")
