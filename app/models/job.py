"""Job-side models: analysis of the posting, company research, requirement matching, and the
human-in-the-loop questions/answers."""

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field, HttpUrl, TypeAdapter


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
