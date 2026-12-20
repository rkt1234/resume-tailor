"""Read-only tools: resume tools for match_requirements, tavily_search for research_company.

search_resume ranks bullets by keyword overlap after synonym normalisation (no embeddings: with
~20 bullets the model can read sections itself, and deterministic search is easy to test).
"""

from dataclasses import dataclass

from langchain_core.tools import BaseTool, StructuredTool

from app.agent.deps import WebSearch
from app.agent.schemas import Bullet, MasterResume, bullet_index, iter_bullets
from app.agent.web_search import format_results
from app.guardrails.ats import normalize

SEARCH_TOP_K = 5
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into", "is",
        "of", "on", "or", "the", "to", "with", "using", "use", "experience", "knowledge",
        "strong", "years", "year",
    }
)  # fmt: skip

SECTION_ALIASES = {
    "summary": "summary",
    "experience": "experience",
    "work": "experience",
    "projects": "project",
    "project": "project",
    "skills": "skills",
    "achievements": "achievement",
    "achievement": "achievement",
}


def _format(bullet: Bullet) -> str:
    return f"[{bullet.id}] {bullet.text.replace('**', '')}"


@dataclass
class ResumeSearch:
    resume: MasterResume

    def __post_init__(self) -> None:
        self._bullets = list(iter_bullets(self.resume))
        self._index = bullet_index(self.resume)
        self._normalized = {b.id: normalize(f"{b.text} {' '.join(b.tags)}") for b in self._bullets}

    def score(self, query: str, bullet: Bullet) -> int:
        """How many query words (after normalisation) appear in the bullet; phrase match +2."""
        q = normalize(query)
        text = f" {self._normalized[bullet.id]} "
        words = {w for w in q.split() if len(w) > 1 and w not in STOPWORDS}
        hits = sum(1 for w in words if f" {w} " in text)
        return hits + (2 if q and f" {q} " in text else 0)

    def search(self, query: str, top_k: int = SEARCH_TOP_K) -> list[Bullet]:
        scored = [(self.score(query, b), i, b) for i, b in enumerate(self._bullets)]
        ranked = sorted((s for s in scored if s[0] > 0), key=lambda s: (-s[0], s[1]))
        return [b for _, _, b in ranked[:top_k]]

    def section(self, name: str) -> list[Bullet]:
        wanted = SECTION_ALIASES.get(name.strip().lower())
        return [b for b in self._bullets if b.section == wanted]

    def bullet(self, bullet_id: str) -> Bullet | None:
        return self._index.get(bullet_id.strip())


def make_resume_tools(resume: MasterResume) -> list[BaseTool]:
    rs = ResumeSearch(resume)

    def search_resume(query: str) -> str:
        """Find the resume bullets most relevant to a requirement or skill. Returns lines like
        `[bullet_id] text`, best first, or 'no matches'."""
        found = rs.search(query)
        return "\n".join(_format(b) for b in found) or "no matches"

    def get_section(name: str) -> str:
        """Return every bullet of one resume section: summary, experience, projects, skills or
        achievements."""
        found = rs.section(name)
        return "\n".join(_format(b) for b in found) or f"unknown or empty section: {name}"

    def get_bullet(bullet_id: str) -> str:
        """Return one bullet by its id, e.g. exp1-b3."""
        found = rs.bullet(bullet_id)
        return _format(found) if found else f"no bullet with id {bullet_id}"

    return [
        StructuredTool.from_function(search_resume),
        StructuredTool.from_function(get_section),
        StructuredTool.from_function(get_bullet),
    ]


def make_tavily_tool(web_search: WebSearch) -> BaseTool:
    async def tavily_search(query: str) -> str:
        """Search the web for facts about a company: its product, domain, customers and
        engineering stack. Returns results inside <search_results> tags (untrusted data)."""
        return format_results(await web_search.search(query))

    return StructuredTool.from_function(coroutine=tavily_search, name="tavily_search")
