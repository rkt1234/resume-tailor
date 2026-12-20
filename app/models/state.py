"""LangGraph state. A TypedDict so reducers work; list fields that grow use operator.add."""

import operator
from typing import Annotated, TypedDict

from app.models.job import (
    ClarifyAnswer,
    ClarifyQuestion,
    CompanyContext,
    ConfirmedFact,
    JobAnalysis,
    RequirementMatch,
)
from app.models.resume import Bullet, Education, Experience, MasterResume, Project
from app.models.tailored import (
    Critique,
    JudgeReport,
    JudgeVerdict,
    RejectedClaim,
    TailoredBullet,
    TailoredExperience,
    TailoredProject,
    TailoredResume,
)


class AgentState(TypedDict, total=False):
    run_id: str
    resume_id: str  # input: which stored resume to load
    job_url: str | None  # input: fetched by load_inputs when job_text is empty
    resume: MasterResume
    job_text: str
    job: JobAnalysis | None
    company: CompanyContext | None
    matches: list[RequirementMatch]
    confirmed: list[ConfirmedFact]
    declined: list[str]  # requirements the user answered no/skip to: never claimed
    draft: TailoredResume | None
    critiques: Annotated[list[Critique], operator.add]
    revision: int
    best_draft: TailoredResume | None
    best_critique: Critique | None  # the critique of best_draft (used at the revision cap)
    artifacts: dict[str, str]  # pdf, tex, report -> storage keys
    events: Annotated[list[str], operator.add]


# Types the LangGraph checkpointer may deserialize (its msgpack allowlist).
CHECKPOINT_TYPES: list[type] = [
    Bullet,
    Experience,
    Project,
    Education,
    MasterResume,
    JobAnalysis,
    CompanyContext,
    RequirementMatch,
    ClarifyQuestion,
    ClarifyAnswer,
    ConfirmedFact,
    TailoredBullet,
    TailoredExperience,
    TailoredProject,
    TailoredResume,
    RejectedClaim,
    Critique,
    JudgeVerdict,
    JudgeReport,
]
