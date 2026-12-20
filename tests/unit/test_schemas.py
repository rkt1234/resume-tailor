import json
from pathlib import Path

from app.agent.schemas import (
    SUMMARY_ID,
    MasterResume,
    ParsedResume,
    bullet_index,
    iter_bullets,
    skills_bullet_id,
)

SAMPLE = Path(__file__).resolve().parents[2] / "data" / "sample_resume.json"


def load_sample() -> MasterResume:
    return MasterResume.model_validate(json.loads(SAMPLE.read_text()))


def test_sample_resume_is_valid() -> None:
    resume = load_sample()
    assert resume.name == "Ravikant Tiwari"
    assert len(resume.experience) == 2
    assert resume.experience[0].bullets[0].id == "exp1-b1"


def test_bullet_ids_are_unique_and_cover_every_section() -> None:
    resume = load_sample()
    ids = [b.id for b in iter_bullets(resume)]
    assert len(ids) == len(set(ids))
    assert SUMMARY_ID in ids
    assert skills_bullet_id("GenAI & LLMs") in ids
    assert {"exp1-b1", "exp2-b3", "proj1-b3", "ach-2"} <= set(ids)


def test_bullet_index_lookup() -> None:
    index = bullet_index(load_sample())
    assert "7K mandate setups daily" in index["exp1-b4"].text


def test_skills_bullet_id_is_a_slug() -> None:
    assert skills_bullet_id("Cloud & DevOps") == "skills-cloud---devops"


def test_parsed_resume_gets_code_assigned_ids() -> None:
    parsed = ParsedResume.model_validate(
        {
            "name": "A",
            "contact": [{"key": "Email", "value": "a@b.com"}],
            "summary": "s",
            "experience": [
                {"company": "C", "title": "T", "dates": "2024", "bullets": ["one", "two"]}
            ],
            "projects": [{"name": "P", "bullets": ["p1"]}],
            "skills": [{"category": "Lang", "items": ["Python"]}],
            "education": [],
            "achievements": ["won"],
        }
    )
    master = parsed.to_master()
    assert master.contact == {"email": "a@b.com"}
    assert [b.id for b in master.experience[0].bullets] == ["exp1-b1", "exp1-b2"]
    assert master.projects[0].bullets[0].id == "proj1-b1"
    assert master.achievements[0].id == "ach-1"
    assert master.skills == {"Lang": ["Python"]}


def test_company_sources_must_be_http_urls() -> None:
    import pytest
    from pydantic import ValidationError

    from app.agent.schemas import CompanyContext

    ok = CompanyContext(summary="s", tech_hints=[], sources=["https://a.io/x"])
    assert ok.sources == ["https://a.io/x"]
    with pytest.raises(ValidationError):
        CompanyContext(summary="s", tech_hints=[], sources=["javascript:alert(1)"])
