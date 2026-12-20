"""All Pydantic v2 models for the agent (PRD "Graph state and data models").

Bullet text may contain `**bold**` spans, mirroring the bold lead phrases in the candidate's
resume. The renderer escapes the text first and only then turns `**...**` into \\textbf{...}.
"""

import operator
from collections.abc import Iterator
from typing import Annotated, Literal, TypedDict

from pydantic import AfterValidator, BaseModel, Field, HttpUrl, TypeAdapter

BulletSection = Literal["experience", "project", "skills", "summary", "achievement"]


class Bullet(BaseModel):
    id: str  # e.g. "exp1-b3"
    section: BulletSection
    text: str
    tags: list[str] = []  # skills/tech mentioned


class Experience(BaseModel):
    company: str
    title: str
    dates: str
    tech: list[str] = []  # the "[Python, FastAPI, ...]" line under the company
    bullets: list[Bullet]


class Project(BaseModel):
    name: str
    tech: list[str] = []
    link: str | None = None
    bullets: list[Bullet]


class Education(BaseModel):
    institution: str
    degree: str
    dates: str
    details: str | None = None  # e.g. "CGPA: 8.07/10"


class MasterResume(BaseModel):
    name: str
    contact: dict[str, str]  # phone, email, linkedin, github, ... (order is kept)
    summary: str
    experience: list[Experience]
    projects: list[Project]
    skills: dict[str, list[str]]  # category -> items
    education: list[Education]
    achievements: list[Bullet] = []


SUMMARY_ID = "summary"


def skills_bullet_id(category: str) -> str:
    slug = "".join(ch if ch.isalnum() else "-" for ch in category.lower()).strip("-")
    return f"skills-{slug}"


def iter_bullets(resume: MasterResume) -> Iterator[Bullet]:
    """Every citable piece of evidence in the resume, each with a stable id.

    The summary and each skills category become synthetic bullets so the writer can cite them.
    """
    yield Bullet(id=SUMMARY_ID, section="summary", text=resume.summary)
    for exp in resume.experience:
        yield from exp.bullets
    for proj in resume.projects:
        yield from proj.bullets
    for category, items in resume.skills.items():
        text = f"{category}: {', '.join(items)}"
        yield Bullet(id=skills_bullet_id(category), section="skills", text=text, tags=items)
    yield from resume.achievements


def bullet_index(resume: MasterResume) -> dict[str, Bullet]:
    return {b.id: b for b in iter_bullets(resume)}


class ResumeCreated(BaseModel):
    id: str
    resume: MasterResume


# --- PDF upload parsing -----------------------------------------------------------------------
# Gemini structured output handles lists better than free-form dicts, and bullet ids must be
# assigned by code (stable, never invented), so the LLM fills this flat shape and
# `ParsedResume.to_master()` turns it into a MasterResume.


class ParsedKeyValue(BaseModel):
    key: str  # contact: phone | email | linkedin | github | ...; skills: category name
    value: str


class ParsedSkillGroup(BaseModel):
    category: str
    items: list[str]


class ParsedExperience(BaseModel):
    company: str
    title: str
    dates: str
    tech: list[str] = []
    bullets: list[str]


class ParsedProject(BaseModel):
    name: str
    tech: list[str] = []
    link: str | None = None
    bullets: list[str]


class ParsedResume(BaseModel):
    name: str
    contact: list[ParsedKeyValue]
    summary: str
    experience: list[ParsedExperience]
    projects: list[ParsedProject]
    skills: list[ParsedSkillGroup]
    education: list[Education]
    achievements: list[str] = []

    def to_master(self) -> MasterResume:
        def bullets(prefix: str, section: BulletSection, texts: list[str]) -> list[Bullet]:
            return [
                Bullet(id=f"{prefix}-b{i}", section=section, text=t) for i, t in enumerate(texts, 1)
            ]

        return MasterResume(
            name=self.name,
            contact={kv.key.lower(): kv.value for kv in self.contact},
            summary=self.summary,
            experience=[
                Experience(
                    company=e.company,
                    title=e.title,
                    dates=e.dates,
                    tech=e.tech,
                    bullets=bullets(f"exp{i}", "experience", e.bullets),
                )
                for i, e in enumerate(self.experience, 1)
            ],
            projects=[
                Project(
                    name=p.name,
                    tech=p.tech,
                    link=p.link,
                    bullets=bullets(f"proj{i}", "project", p.bullets),
                )
                for i, p in enumerate(self.projects, 1)
            ],
            skills={g.category: g.items for g in self.skills},
            education=self.education,
            achievements=[
                Bullet(id=f"ach-{i}", section="achievement", text=t)
                for i, t in enumerate(self.achievements, 1)
            ],
        )


# --- Job analysis, research and matching (PRD "Graph state and data models") ------------------


class JobAnalysis(BaseModel):
    title: str
    company: str | None = None
    seniority: str
    must_have: list[str]
    nice_to_have: list[str]
    keywords: list[str] = Field(description="<= 40 ATS keywords, normalised lowercase")
    needs_research: bool
    research_reason: str


def _http_url(value: str) -> str:
    """Validate like HttpUrl but keep a plain str (the checkpointer can't serialise Url objects)."""
    TypeAdapter(HttpUrl).validate_python(value)
    return value


WebUrl = Annotated[str, AfterValidator(_http_url)]


class CompanyContext(BaseModel):
    summary: str
    tech_hints: list[str]
    sources: list[WebUrl]


class RequirementMatch(BaseModel):
    requirement: str
    priority: Literal["must", "nice"]
    status: Literal["matched", "partial", "missing"]
    evidence_ids: list[str]


class MatchReport(BaseModel):
    """Final structured answer of match_requirements (wraps the list for structured output)."""

    matches: list[RequirementMatch]


class ClarifyQuestion(BaseModel):
    id: str
    requirement: str
    question: str


class ClarifyAnswer(BaseModel):
    question_id: str
    answer: Literal["yes", "no", "skip"]
    evidence: str | None = Field(default=None, max_length=300)  # required when answer == "yes"


class ConfirmedFact(BaseModel):
    id: str  # "uc-1"
    requirement: str
    text: str


# --- Tailored resume --------------------------------------------------------------------------


class TailoredBullet(BaseModel):
    text: str
    source_ids: list[str] = Field(description=">= 1; resume bullet ids or confirmed fact ids")


class TailoredExperience(BaseModel):
    """Header fields are copied verbatim from the master resume by code, never by the LLM."""

    company: str
    title: str
    dates: str
    tech: list[str] = []
    bullets: list[TailoredBullet]


class TailoredProject(BaseModel):
    name: str
    tech: list[str] = []
    link: str | None = None
    bullets: list[TailoredBullet]


class TailoredResume(BaseModel):
    summary: TailoredBullet
    experience: list[TailoredExperience]
    projects: list[TailoredProject]
    skills: dict[str, list[str]]


class SkillGroup(BaseModel):
    category: str
    items: list[str]


class DraftSection(BaseModel):
    index: int = Field(description="0-based index of the role/project in the master resume")
    bullets: list[TailoredBullet]


class ResumeDraft(BaseModel):
    """What the writer LLM returns. `to_tailored()` copies headers from the master resume."""

    summary: TailoredBullet
    experience: list[DraftSection]
    projects: list[DraftSection]
    skills: list[SkillGroup]

    def to_tailored(self, master: MasterResume) -> TailoredResume:
        def pick(sections: list[DraftSection], count: int) -> dict[int, list[TailoredBullet]]:
            return {s.index: s.bullets for s in sections if 0 <= s.index < count and s.bullets}

        exp = pick(self.experience, len(master.experience))
        proj = pick(self.projects, len(master.projects))
        return TailoredResume(
            summary=self.summary,
            experience=[
                TailoredExperience(
                    company=e.company, title=e.title, dates=e.dates, tech=e.tech, bullets=exp[i]
                )
                for i, e in enumerate(master.experience)
                if i in exp
            ],
            projects=[
                TailoredProject(name=p.name, tech=p.tech, link=p.link, bullets=proj[i])
                for i, p in enumerate(master.projects)
                if i in proj
            ],
            skills={g.category: g.items for g in self.skills if g.items},
        )


class RejectedClaim(BaseModel):
    text: str
    reason: str


class Critique(BaseModel):
    passed: bool
    ats_coverage: float  # 0..1
    missing_keywords: list[str]
    rejected_claims: list[RejectedClaim]
    est_lines: int
    feedback: list[str]


# --- Graph state ------------------------------------------------------------------------------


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
    draft: TailoredResume | None
    critiques: Annotated[list[Critique], operator.add]
    revision: int
    best_draft: TailoredResume | None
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
]
