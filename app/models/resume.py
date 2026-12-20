"""Resume models: the candidate's master resume and the PDF-upload parsing shape.

Bullet text may contain `**bold**` spans, mirroring the bold lead phrases in the candidate's
resume. The renderer escapes the text first and only then turns `**...**` into \\textbf{...}.
"""

from collections.abc import Iterator
from typing import Literal

from pydantic import BaseModel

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
