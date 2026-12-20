"""POST /resumes (JSON body or PDF upload) and GET /resumes/{id}."""

import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Request
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.datastructures import UploadFile  # what request.form() returns

from app.agent.llm import LLMNotConfiguredError
from app.agent.resume_parser import (
    GeminiResumeParser,
    ResumeParseError,
    ResumeParser,
    extract_pdf_text,
)
from app.agent.schemas import MasterResume, ResumeCreated
from app.api.deps import require_api_key
from app.api.errors import ApiError
from app.config import get_settings
from app.db.models import ResumeRow

router = APIRouter(prefix="/resumes", tags=["resumes"], dependencies=[Depends(require_api_key)])

MAX_UPLOAD_BYTES = 5 * 1024 * 1024


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.sessions() as session:
        yield session


def get_resume_parser(request: Request) -> ResumeParser:
    """Tests put a fake on app.state.resume_parser; production uses Gemini."""
    parser: ResumeParser | None = getattr(request.app.state, "resume_parser", None)
    return parser or GeminiResumeParser(get_settings())


async def _read_upload(file: UploadFile) -> bytes:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise ApiError(413, "file_too_large", "upload is larger than 5 MB")
    if not data.startswith(b"%PDF"):
        raise ApiError(415, "unsupported_media_type", "only PDF uploads are supported")
    return data


async def _resume_from_pdf(request: Request, parser: ResumeParser) -> MasterResume:
    form = await request.form()
    file = form.get("file")
    if not isinstance(file, UploadFile):
        raise ApiError(422, "validation_error", "multipart body needs a 'file' field")
    data = await _read_upload(file)
    try:
        return await parser.parse(extract_pdf_text(data))
    except ResumeParseError as exc:
        raise ApiError(422, "unparseable_resume", str(exc)) from exc
    except LLMNotConfiguredError as exc:
        raise ApiError(503, "llm_not_configured", str(exc)) from exc


async def _resume_from_json(request: Request) -> MasterResume:
    try:
        return MasterResume.model_validate_json(await request.body())
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        raise ApiError(422, "validation_error", f"{where}: {first['msg']}") from exc


@router.post("", status_code=201, response_model=ResumeCreated)
async def create_resume(
    request: Request,
    session: AsyncSession = Depends(get_session),
    parser: ResumeParser = Depends(get_resume_parser),
) -> ResumeCreated:
    """Upload a master resume as a JSON body, or a PDF as multipart field `file`.

    A PDF is parsed into a MasterResume by Gemini and returned for review.
    """
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("multipart/form-data"):
        resume = await _resume_from_pdf(request, parser)
    elif content_type.startswith("application/json"):
        resume = await _resume_from_json(request)
    else:
        raise ApiError(415, "unsupported_media_type", "send JSON or multipart/form-data")

    row = ResumeRow(name=resume.name, data=resume.model_dump(mode="json"))
    session.add(row)
    await session.commit()
    return ResumeCreated(id=str(row.id), resume=resume)


@router.get("/{resume_id}", response_model=ResumeCreated)
async def get_resume(resume_id: str, session: AsyncSession = Depends(get_session)) -> ResumeCreated:
    try:
        key = uuid.UUID(resume_id)
    except ValueError as exc:
        raise ApiError(404, "not_found", "resume not found") from exc
    row = await session.get(ResumeRow, key)
    if row is None:
        raise ApiError(404, "not_found", "resume not found")
    return ResumeCreated(id=str(row.id), resume=MasterResume.model_validate(row.data))
