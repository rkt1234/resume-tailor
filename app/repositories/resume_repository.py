"""Master resumes, kept in memory (lost when the server restarts)."""

import uuid

from app.models import MasterResume


class ResumeRepository:
    def __init__(self) -> None:
        self._resumes: dict[str, MasterResume] = {}

    async def add(self, resume: MasterResume) -> str:
        resume_id = str(uuid.uuid4())
        self._resumes[resume_id] = resume
        return resume_id

    async def get(self, resume_id: str) -> MasterResume | None:
        return self._resumes.get(resume_id)
