"""Scripted LLM outputs + deps for running the real graph with a fake model."""

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from app.config import Settings
from app.deps import AgentDeps
from app.graph import compile_graph, make_serializer
from app.models import (
    DraftSection,
    JobAnalysis,
    JudgeReport,
    MasterResume,
    MatchReport,
    RequirementMatch,
    ResumeDraft,
    SkillGroup,
    TailoredBullet,
)
from app.repositories.artifact_repository import ArtifactRepository
from tests.fakes import FakeChatModel, fake_chat

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RESUME = MasterResume.model_validate(
    json.loads((ROOT / "data/sample_resume.json").read_text())
)
SAMPLE_JOB = (ROOT / "data/sample_job.txt").read_text()
RESUME_ID = "resume-1"


def job_analysis(**overrides: Any) -> JobAnalysis:
    data: dict[str, Any] = {
        "title": "Backend Engineer, GenAI Platform",
        "company": "Zentrovale Dynamics",
        "seniority": "mid",
        "must_have": ["Python", "FastAPI", "PostgreSQL", "Go"],
        "nice_to_have": ["LangGraph"],
        "keywords": ["Python", "FastAPI", "postgresql", "python", "Go", "langgraph"],
        "needs_research": False,
        "research_reason": "the posting describes the product and stack",
    }
    data.update(overrides)
    return JobAnalysis(**data)


def match_report(go: str = "partial") -> MatchReport:
    return MatchReport(
        matches=[
            RequirementMatch(
                requirement="Python", priority="must", status="matched", evidence_ids=["summary"]
            ),
            RequirementMatch(
                requirement="FastAPI",
                priority="must",
                status="matched",
                evidence_ids=["proj1-b3", "made-up-id"],
            ),
            RequirementMatch(
                requirement="PostgreSQL",
                priority="must",
                status="matched",
                evidence_ids=["exp2-b3"],
            ),
            RequirementMatch(
                requirement="Go",
                priority="must",
                status=go,
                evidence_ids=[] if go == "missing" else ["exp1-b1"],
            ),
        ]
    )


def resume_draft() -> ResumeDraft:
    exp = SAMPLE_RESUME.experience
    return ResumeDraft(
        summary=TailoredBullet(
            text="**Backend & GenAI Engineer** building Python and LLM features.",
            source_ids=["summary"],
        ),
        experience=[
            DraftSection(
                index=i,
                bullets=[TailoredBullet(text=b.text, source_ids=[b.id]) for b in e.bullets[:3]],
            )
            for i, e in enumerate(exp)
        ],
        projects=[
            DraftSection(
                index=0,
                bullets=[
                    TailoredBullet(text=b.text, source_ids=[b.id])
                    for b in SAMPLE_RESUME.projects[0].bullets
                ],
            )
        ],
        skills=[SkillGroup(category=k, items=v) for k, v in SAMPLE_RESUME.skills.items()],
    )


def scripted_model(go: str = "partial") -> FakeChatModel:
    """go="missing" makes clarify_gaps interrupt with one question."""
    from tests.fakes import tool_call

    return FakeChatModel(
        structured={
            "JobAnalysis": [job_analysis()],
            "MatchReport": [match_report(go)],
            "ResumeDraft": [resume_draft()],
            "JudgeReport": [JudgeReport(verdicts=[])],  # no bullet flagged
        },
        tool_turns=[
            tool_call("search_resume", {"query": "PostgreSQL"}, "c1"),
            tool_call("get_bullet", {"bullet_id": "exp2-b3"}, "c2"),
        ],
    )


async def _load(resume_id: str) -> MasterResume | None:
    return SAMPLE_RESUME if resume_id == RESUME_ID else None


@pytest.fixture
def model() -> FakeChatModel:
    return scripted_model()


@pytest.fixture
def make_deps(tmp_path: Path) -> Callable[[FakeChatModel], AgentDeps]:
    def build(model: FakeChatModel) -> AgentDeps:
        return AgentDeps(
            settings=Settings(_env_file=None, max_tool_calls=12),  # type: ignore[call-arg]
            chat=fake_chat(model),  # type: ignore[arg-type]
            load_resume=_load,
            artifacts=ArtifactRepository(tmp_path / "artifacts"),
        )

    return build


@pytest.fixture
def graph(
    model: FakeChatModel, make_deps: Callable[[FakeChatModel], AgentDeps]
) -> CompiledStateGraph:
    return compile_graph(make_deps(model), InMemorySaver(serde=make_serializer()))


needs_tectonic = pytest.mark.skipif(shutil.which("tectonic") is None, reason="tectonic missing")
