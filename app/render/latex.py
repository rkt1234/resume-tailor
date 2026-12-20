"""LaTeX rendering: escape -> Jinja2 template -> Tectonic -> page count -> page fit.

Safety: the Jinja environment escapes EVERY `((( ... )))` value through `latex_escape()` unless the
value was produced by one of our own filters (`inline`, `url`), which escape first themselves.
So no raw user or LLM text can reach LaTeX, which also blocks `\\input` / `\\write18` injection.
"""

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pypdf import PdfReader

from app.agent.schemas import MasterResume, TailoredResume

TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "templates"
TEMPLATE_NAME = "resume.tex.j2"
COMPILE_TIMEOUT_S = 30
MAX_FIT_ATTEMPTS = 4

# ---------------------------------------------------------------------------------------------
# Escaping
# ---------------------------------------------------------------------------------------------

_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_ESCAPE_RE = re.compile("|".join(re.escape(ch) for ch in _ESCAPES))
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


class Tex(str):
    """A string that is already valid, safe LaTeX. Only this module creates these."""


def latex_escape(text: str) -> str:
    """Escape LaTeX special characters: & % $ # _ { } ~ ^ \\ . Newlines become spaces."""
    flat = " ".join(str(text).split())
    return _ESCAPE_RE.sub(lambda m: _ESCAPES[m.group(0)], flat)


def format_inline(text: str) -> Tex:
    """Escape, then turn `**bold**` into \\textbf{bold}. Stray `**` are dropped."""
    escaped = latex_escape(text)
    bolded = _BOLD_RE.sub(r"\\textbf{\1}", escaped)
    return Tex(bolded.replace("**", ""))


_SAFE_URL_RE = re.compile(r"^(https?://|mailto:)[^\s\\{}]+$")


def latex_url(url: str) -> Tex | None:
    """A URL safe for \\href's first argument, or None if it isn't an http(s)/mailto URL."""
    if not _SAFE_URL_RE.match(url):
        return None
    return Tex(url.replace("%", r"\%").replace("#", r"\#"))


def strip_markup(text: str) -> str:
    return text.replace("**", "")


# ---------------------------------------------------------------------------------------------
# Document model the template renders (built from a MasterResume, later from a TailoredResume)
# ---------------------------------------------------------------------------------------------


@dataclass
class Entry:
    heading: str  # job title / institution / project name
    dates: str = ""
    subheading: str = ""  # company / degree
    right_sub: str = ""  # e.g. "CGPA: 8.07/10"
    tech: list[str] = field(default_factory=list)
    link: str | None = None
    bullets: list[str] = field(default_factory=list)


@dataclass
class ResumeDocument:
    name: str
    contact: dict[str, str]
    summary: str
    skills: dict[str, list[str]]
    experience: list[Entry]
    projects: list[Entry]
    education: list[Entry]
    achievements: list[str]


def document_from_master(resume: MasterResume) -> ResumeDocument:
    return ResumeDocument(
        name=resume.name,
        contact=dict(resume.contact),
        summary=resume.summary,
        skills={k: list(v) for k, v in resume.skills.items()},
        experience=[
            Entry(
                heading=e.title,
                dates=e.dates,
                subheading=e.company,
                tech=list(e.tech),
                bullets=[b.text for b in e.bullets],
            )
            for e in resume.experience
        ],
        projects=[
            Entry(
                heading=p.name, tech=list(p.tech), link=p.link, bullets=[b.text for b in p.bullets]
            )
            for p in resume.projects
        ],
        education=[
            Entry(
                heading=ed.institution,
                dates=ed.dates,
                subheading=ed.degree,
                right_sub=ed.details or "",
            )
            for ed in resume.education
        ],
        achievements=[a.text for a in resume.achievements],
    )


def document_from_tailored(tailored: TailoredResume, master: MasterResume) -> ResumeDocument:
    """Tailored summary, bullets and skills; name, contact, education, achievements from master."""
    base = document_from_master(master)
    base.summary = tailored.summary.text
    base.skills = {k: list(v) for k, v in tailored.skills.items()} or base.skills
    base.experience = [
        Entry(
            heading=e.title,
            dates=e.dates,
            subheading=e.company,
            tech=list(e.tech),
            bullets=[b.text for b in e.bullets],
        )
        for e in tailored.experience
    ]
    base.projects = [
        Entry(heading=p.name, tech=list(p.tech), link=p.link, bullets=[b.text for b in p.bullets])
        for p in tailored.projects
    ]
    return base


# ---------------------------------------------------------------------------------------------
# Template
# ---------------------------------------------------------------------------------------------

_CONTACT_LABELS = {"linkedin": "LinkedIn", "github": "GitHub", "leetcode": "LeetCode", "gfg": "GFG"}


# Postgres jsonb does not keep dict key order, so the header uses a fixed order instead.
_CONTACT_ORDER = ["phone", "email", "location", "linkedin", "github", "website", "leetcode", "gfg"]


def _contact_rank(key: str) -> tuple[int, str]:
    return (_CONTACT_ORDER.index(key) if key in _CONTACT_ORDER else len(_CONTACT_ORDER), key)


def contact_lines(contact: dict[str, str]) -> list[list[tuple[str, str | None]]]:
    """Two header lines of (label, url) pairs: plain details first, then profile links."""
    details: list[tuple[str, str | None]] = []
    links: list[tuple[str, str | None]] = []
    for key in sorted(contact, key=_contact_rank):
        value = contact[key]
        if key == "email":
            details.append((value, f"mailto:{value}"))
        elif value.startswith(("http://", "https://")):
            links.append((_CONTACT_LABELS.get(key, key.title()), value))
        else:
            details.append((value, None))
    return [line for line in (details, links) if line]


def _finalize(value: object) -> str:
    if isinstance(value, Tex):
        return value
    return latex_escape("" if value is None else str(value))


def _url_filter(url: str | None) -> Tex:
    return (latex_url(url) if url else None) or Tex("")


def make_env() -> Environment:
    env = Environment(
        loader=FileSystemLoader(TEMPLATES_DIR),
        block_start_string="((*",
        block_end_string="*))",
        variable_start_string="(((",
        variable_end_string=")))",
        comment_start_string="((=",
        comment_end_string="=))",
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,
        undefined=StrictUndefined,
        finalize=_finalize,
    )
    env.filters["inline"] = format_inline
    env.filters["url"] = _url_filter
    return env


def render_tex(doc: ResumeDocument) -> str:
    template = make_env().get_template(TEMPLATE_NAME)
    return template.render(doc=doc, contact_lines=contact_lines(doc.contact))


# ---------------------------------------------------------------------------------------------
# Compile + page count
# ---------------------------------------------------------------------------------------------


class LatexCompileError(RuntimeError):
    pass


def compile_pdf(tex: str, timeout_s: int = COMPILE_TIMEOUT_S) -> bytes:
    """Compile with Tectonic in a temp dir. Untrusted mode: no shell-escape, no external tools."""
    binary = shutil.which("tectonic")
    if binary is None:
        raise LatexCompileError("tectonic is not installed")
    with tempfile.TemporaryDirectory(prefix="resume-") as tmp:
        src = Path(tmp) / "resume.tex"
        src.write_text(tex, encoding="utf-8")
        cmd = [binary, "-X", "compile", "--untrusted", str(src), "--outdir", tmp]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise LatexCompileError(f"tectonic timed out after {timeout_s}s") from exc
        if proc.returncode != 0:
            raise LatexCompileError(proc.stderr[-2000:] or "tectonic failed")
        return (Path(tmp) / "resume.pdf").read_bytes()


def count_pages(pdf: bytes) -> int:
    return len(PdfReader(BytesIO(pdf)).pages)


# ---------------------------------------------------------------------------------------------
# Page fit
# ---------------------------------------------------------------------------------------------


def keyword_hits(text: str, keywords: list[str]) -> int:
    plain = strip_markup(text).lower()
    return sum(1 for kw in keywords if re.search(rf"(?<!\w){re.escape(kw.lower())}(?!\w)", plain))


def drop_lowest_relevance_bullet(doc: ResumeDocument, keywords: list[str]) -> str | None:
    """Remove the bullet with the fewest keyword hits; never the last bullet of an entry.

    Ties go to the later bullet (resumes list the strongest points first). Returns the removed
    text, or None if nothing can be removed.
    """
    candidates: list[tuple[int, int, list[str], int]] = []  # (hits, -order, bullets, index)
    order = 0
    groups = [e.bullets for e in doc.experience + doc.projects] + [doc.achievements]
    for bullets in groups:
        if len(bullets) < 2:
            order += len(bullets)
            continue
        for i, text in enumerate(bullets):
            candidates.append((keyword_hits(text, keywords), -order, bullets, i))
            order += 1
    if not candidates:
        return None
    _, _, bullets, index = min(candidates, key=lambda c: (c[0], c[1]))
    return bullets.pop(index)


@dataclass
class RenderResult:
    tex: str
    pdf: bytes
    pages: int
    dropped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def render_to_fit(doc: ResumeDocument, keywords: list[str] | None = None) -> RenderResult:
    """Render; while over one page, drop the lowest-relevance bullet and recompile (max 4 times)."""
    keywords = keywords or []
    dropped: list[str] = []
    tex = render_tex(doc)
    pdf = compile_pdf(tex)
    pages = count_pages(pdf)
    for _ in range(MAX_FIT_ATTEMPTS):
        if pages <= 1:
            break
        removed = drop_lowest_relevance_bullet(doc, keywords)
        if removed is None:
            break
        dropped.append(strip_markup(removed))
        tex = render_tex(doc)
        pdf = compile_pdf(tex)
        pages = count_pages(pdf)
    warnings = (
        [f"resume is {pages} pages after trimming {len(dropped)} bullets"] if pages > 1 else []
    )
    return RenderResult(tex=tex, pdf=pdf, pages=pages, dropped=dropped, warnings=warnings)
