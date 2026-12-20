"""The tailored resume the writer produces, and the critic's verdict on it."""

from typing import Literal

from pydantic import BaseModel, Field

from app.models.resume import MasterResume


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
    uncovered_requirements: list[str] = []  # job requirements with evidence the draft dropped
    style_issues: list[str] = []  # pasted job phrases, repeated lead phrases


class JudgeVerdict(BaseModel):
    index: int = Field(description="the [n] number of the bullet being judged")
    support: str = Field(
        default="",
        description="the exact source words that back the bullet's boldest claim and every "
        "word of its lead phrase, or 'none' if some of it has no source",
    )
    verdict: Literal["supported", "unsupported"]
    reason: str = Field(description="one line")


class JudgeReport(BaseModel):
    """The critic LLM's labels for the bullets that passed the deterministic checks."""

    verdicts: list[JudgeVerdict]
