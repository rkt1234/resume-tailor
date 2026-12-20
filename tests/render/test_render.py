"""Template rendering, page-fit logic and the golden test (Tectonic + pdftotext)."""

import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from app.agent.schemas import MasterResume
from app.render.latex import (
    Entry,
    ResumeDocument,
    compile_pdf,
    count_pages,
    document_from_master,
    drop_lowest_relevance_bullet,
    render_tex,
    render_to_fit,
)

SAMPLE = Path(__file__).resolve().parents[2] / "data" / "sample_resume.json"
SECTION_HEADERS = [
    "Professional Summary",
    "Technical Skills",
    "Experience",
    "Projects",
    "Education",
    "Achievements",
]

needs_tectonic = pytest.mark.skipif(shutil.which("tectonic") is None, reason="tectonic missing")
needs_pdftotext = pytest.mark.skipif(shutil.which("pdftotext") is None, reason="pdftotext missing")


def sample_doc() -> ResumeDocument:
    resume = MasterResume.model_validate(json.loads(SAMPLE.read_text()))
    return document_from_master(resume)


def pdftotext(pdf: bytes) -> str:
    out = subprocess.run(["pdftotext", "-", "-"], input=pdf, capture_output=True, check=True)
    return out.stdout.decode()


# --- template (no compile) --------------------------------------------------------------------


def test_render_tex_contains_escaped_content() -> None:
    tex = render_tex(sample_doc())
    assert r"\section{Professional Summary}" in tex
    assert r"\textbf{Backend \& GenAI Engineer}" in tex
    assert r"workload by \textbf{30\%}" in tex
    assert r"\href{https://leetcode.com/example_user/}{LeetCode}" in tex
    for delimiter in ("(((", ")))", "((*", "*))"):  # no unrendered Jinja
        assert delimiter not in tex


def test_malicious_strings_cannot_inject_latex() -> None:
    doc = sample_doc()
    doc.name = r"\input{/etc/passwd}"
    doc.experience[0].bullets[0] = r"**x** \write18{curl evil} $\$ 100%"
    doc.skills = {"A_B": [r"\def\x{1}"]}
    tex = render_tex(doc)
    assert r"\input{/etc/passwd}" not in tex
    assert r"\write18{" not in tex
    assert r"\def\x" not in tex
    assert r"A\_B" in tex


def test_bad_project_link_is_not_rendered() -> None:
    doc = sample_doc()
    doc.projects[0].link = "javascript:alert(1)"
    assert "javascript" not in render_tex(doc)


# --- page-fit choice (no compile) ---------------------------------------------------------------


def _doc_with(groups: list[list[str]], achievements: list[str] | None = None) -> ResumeDocument:
    return ResumeDocument(
        name="N",
        contact={},
        summary="s",
        skills={},
        experience=[Entry(heading=f"job{i}", bullets=list(b)) for i, b in enumerate(groups)],
        projects=[],
        education=[],
        achievements=achievements or [],
    )


def test_drop_removes_fewest_keyword_hits() -> None:
    doc = _doc_with([["python fastapi", "made coffee", "kubernetes python"]])
    assert drop_lowest_relevance_bullet(doc, ["python", "fastapi", "kubernetes"]) == "made coffee"
    assert doc.experience[0].bullets == ["python fastapi", "kubernetes python"]


def test_drop_never_removes_last_bullet_of_a_role() -> None:
    doc = _doc_with([["only bullet"], ["python", "unrelated"]])
    assert drop_lowest_relevance_bullet(doc, ["python"]) == "unrelated"
    assert drop_lowest_relevance_bullet(doc, ["python"]) is None
    assert doc.experience[0].bullets == ["only bullet"]
    assert doc.experience[1].bullets == ["python"]


def test_drop_ties_go_to_the_later_bullet() -> None:
    doc = _doc_with([["first", "second"], ["third", "fourth"]])
    assert drop_lowest_relevance_bullet(doc, []) == "fourth"


def test_keyword_match_ignores_bold_markup_and_partial_words() -> None:
    doc = _doc_with([["**Go** services", "Google ads"]])
    assert drop_lowest_relevance_bullet(doc, ["go"]) == "Google ads"


# --- compile + golden -------------------------------------------------------------------------


@needs_tectonic
@needs_pdftotext
def test_golden_sample_resume_is_one_page_with_every_section() -> None:
    result = render_to_fit(sample_doc())
    assert result.pages == 1
    assert result.dropped == []
    assert result.warnings == []
    text = pdftotext(result.pdf)
    for header in SECTION_HEADERS:
        assert header in text, f"missing section header {header!r}"
    assert "Ravikant Tiwari" in text
    assert "7K mandate setups daily" in text


@needs_tectonic
def test_overlong_resume_is_trimmed_to_one_page() -> None:
    doc = sample_doc()
    extra = copy.deepcopy(doc.experience[0])
    extra.heading = "Extra Role"
    extra.bullets = extra.bullets[:1]  # a heading + one 3-line bullet: just over the page
    doc.experience.append(extra)
    assert count_pages(compile_pdf(render_tex(copy.deepcopy(doc)))) > 1

    result = render_to_fit(doc, keywords=["python", "fastapi", "aws"])
    assert result.pages == 1
    assert 1 <= len(result.dropped) <= 4
    assert all(len(e.bullets) >= 1 for e in doc.experience)


@needs_tectonic
def test_hopeless_resume_returns_with_warning() -> None:
    long_bullet = "word " * 120
    doc = _doc_with([[long_bullet] * 2 for _ in range(12)])
    result = render_to_fit(doc)
    assert result.pages > 1
    assert len(result.dropped) == 4
    assert result.warnings and "pages" in result.warnings[0]


def test_contact_order_does_not_depend_on_dict_order() -> None:
    from app.render.latex import contact_lines

    scrambled = {
        "gfg": "https://g.fg/x",
        "email": "a@b.com",
        "linkedin": "https://linkedin.com/in/x",
        "phone": "+91 1",
        "github": "https://github.com/x",
        "leetcode": "https://leetcode.com/x",
    }
    lines = contact_lines(scrambled)
    assert [label for label, _ in lines[0]] == ["+91 1", "a@b.com"]
    assert [label for label, _ in lines[1]] == ["LinkedIn", "GitHub", "LeetCode", "GFG"]
