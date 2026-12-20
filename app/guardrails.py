"""Deterministic guardrails (free, repeatable, unit-tested). The LLM judge runs only after these.

1. Text normalisation: normalize("Built K8s + Postgres APIs") -> "built kubernetes postgresql apis"
2. ATS keyword coverage: claimable job keywords found in the draft / claimable keywords.
3. Grounding (hallucination guardrail) per bullet: source ids exist, every number and every
   tech term in the bullet also appears in the bullet's sources.
4. Length estimate: rough rendered lines vs a one-page budget.
5. Requirement coverage (tailoring): every job requirement the candidate has evidence for must
   be answered by a bullet that cites that evidence, so the writer cannot cut what the job wants.
"""

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from app.models import (
    ConfirmedFact,
    MasterResume,
    RejectedClaim,
    RequirementMatch,
    TailoredBullet,
    TailoredResume,
    bullet_index,
)

SYNONYMS_PATH = Path(__file__).resolve().parents[1] / "data" / "synonyms.yaml"

# Keep characters that carry meaning in tech terms: c++, c#, node.js, ci/cd.
_PUNCT_RE = re.compile(r"[^\w\s+#./-]")
_EDGE_PUNCT_RE = re.compile(r"(?<!\w)[./-]+|[./-]+(?!\w)")


@lru_cache
def load_synonyms(path: Path = SYNONYMS_PATH) -> dict[str, str]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {_basic(str(k)): _basic(str(v)) for k, v in raw.items()}


def _basic(text: str) -> str:
    """Lowercase, drop `**` markup and punctuation, collapse whitespace."""
    text = text.replace("**", "").lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _EDGE_PUNCT_RE.sub(" ", text)
    return " ".join(text.split())


@lru_cache
def _synonym_pattern(variants: tuple[str, ...]) -> re.Pattern[str]:
    alternation = "|".join(re.escape(v) for v in sorted(variants, key=len, reverse=True))
    return re.compile(rf"(?<!\S)(?:{alternation})(?!\S)")


def normalize(text: str, synonyms: dict[str, str] | None = None) -> str:
    """Basic normalisation, then replace whole-word synonym variants in ONE pass (longest first),
    so a replacement is never rewritten again by another rule."""
    syn = load_synonyms() if synonyms is None else synonyms
    basic = _basic(text)
    if not syn:
        return basic
    pattern = _synonym_pattern(tuple(syn))
    return pattern.sub(lambda m: syn[m.group(0)], basic)


def contains_term(normalized_text: str, normalized_term: str) -> bool:
    """Whole-word / whole-phrase match on already-normalised strings."""
    return f" {normalized_term} " in f" {normalized_text} "


def contains_any(normalized_text: str, normalized_terms: list[str]) -> list[str]:
    return [t for t in normalized_terms if t and contains_term(normalized_text, t)]


# ---------------------------------------------------------------------------------------------
# Sources: what each citable id says
# ---------------------------------------------------------------------------------------------


def source_texts(resume: MasterResume, confirmed: list[ConfirmedFact]) -> dict[str, str]:
    """id -> text a bullet citing that id may rely on. Role/project tech lists count as evidence
    for their own bullets (the "[Python, FastAPI, ...]" line under a job)."""
    texts = {bid: b.text for bid, b in bullet_index(resume).items()}
    for exp in resume.experience:
        for b in exp.bullets:
            texts[b.id] = f"{b.text} {exp.title} {' '.join(exp.tech)}"
    for proj in resume.projects:
        for b in proj.bullets:
            texts[b.id] = f"{b.text} {proj.name} {' '.join(proj.tech)}"
    for fact in confirmed:
        texts[fact.id] = f"{fact.requirement}: {fact.text}"
    return texts


def tech_vocabulary(resume: MasterResume, job_keywords: list[str]) -> list[str]:
    """Normalised skill/tech terms: resume skills (and their parenthesised parts), role and
    project tech lists, and the job's ATS keywords."""
    raw: list[str] = list(job_keywords)
    for items in resume.skills.values():
        for item in items:
            m = re.match(r"^(.*?)\s*\((.*)\)$", item)
            raw += [m.group(1), *m.group(2).split(",")] if m else [item]
    for exp in resume.experience:
        raw += exp.tech
    for proj in resume.projects:
        raw += proj.tech
    vocab: list[str] = []
    for term in raw:
        t = normalize(term)
        if len(t) >= 2 and t not in vocab:
            vocab.append(t)
    return vocab


# ---------------------------------------------------------------------------------------------
# Numbers: 7,000 == 7K, 30% stays 30%, 3x stays 3x
# ---------------------------------------------------------------------------------------------

_NUMBER_RE = re.compile(
    r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(%|percent\b|[kKmM](?![a-zA-Z])|x(?![a-zA-Z]))?"
)


def extract_numbers(text: str) -> set[str]:
    """Canonical forms of every number in the text: '7,000'/'7K' -> '7000', '30%' -> '30%'."""
    found: set[str] = set()
    for digits, unit in _NUMBER_RE.findall(text.replace("**", "")):
        value = float(digits.replace(",", ""))
        unit = (unit or "").lower()
        if unit == "k":
            value, unit = value * 1_000, ""
        elif unit == "m":
            value, unit = value * 1_000_000, ""
        elif unit == "percent":
            unit = "%"
        number = f"{value:g}" if value < 1e15 else str(value)
        found.add(f"{number}{unit}")
    return found


# ---------------------------------------------------------------------------------------------
# Grounding (hallucination guardrail)
# ---------------------------------------------------------------------------------------------


@dataclass
class GroundingContext:
    sources: dict[str, str]  # id -> text
    vocabulary: list[str]  # normalised tech terms

    @classmethod
    def build(
        cls, resume: MasterResume, confirmed: list[ConfirmedFact], job_keywords: list[str]
    ) -> "GroundingContext":
        return cls(source_texts(resume, confirmed), tech_vocabulary(resume, job_keywords))


def check_bullet(
    bullet: TailoredBullet, ctx: GroundingContext, whole_resume: bool = False
) -> RejectedClaim | None:
    """Source check, then number check, then tech-term check. None means it passed.

    whole_resume=True (the summary) checks against every source, since a summary sums up the
    whole resume rather than one bullet.
    """
    if not bullet.source_ids or any(i not in ctx.sources for i in bullet.source_ids):
        unknown = [i for i in bullet.source_ids if i not in ctx.sources]
        detail = f"unknown source ids {unknown}" if unknown else "no source ids"
        return RejectedClaim(text=bullet.text, reason=f"unknown_source: {detail}")

    ids = list(ctx.sources) if whole_resume else bullet.source_ids
    source = " ".join(ctx.sources[i] for i in ids)
    extra_numbers = sorted(extract_numbers(bullet.text) - extract_numbers(source))
    if extra_numbers:
        return RejectedClaim(
            text=bullet.text, reason=f"unsupported_metric: {', '.join(extra_numbers)}"
        )

    # The bold lead phrase ("**High-volume payment backend**: ...") is framing; the LLM judge
    # checks it against the sources. Tech terms are checked in the body, where tools are claimed.
    claimed = contains_any(normalize(bullet_body(bullet.text)), ctx.vocabulary)
    norm_source = normalize(source)
    unsupported = [t for t in claimed if not contains_term(norm_source, t)]
    if unsupported:
        return RejectedClaim(
            text=bullet.text, reason=f"unsupported_skill: {', '.join(unsupported)}"
        )
    return None


_LEAD_RE = re.compile(r"^\s*\*\*(.+?)\*\*\s*:\s*")


def split_lead(text: str) -> tuple[str, str]:
    """'**Built X**: did Y' -> ('Built X', 'did Y'). No bold lead -> ('', text)."""
    m = _LEAD_RE.match(text)
    return (m.group(1), text[m.end() :]) if m else ("", text)


def bullet_body(text: str) -> str:
    return split_lead(text)[1]


def copied_phrases(draft: TailoredResume, requirements: list[str]) -> list[str]:
    """Style problems a recruiter would notice: a lead phrase used twice, or a job requirement
    pasted word for word as a lead phrase or into the summary."""
    problems: list[str] = []
    reqs = [normalize(r) for r in requirements if len(r.split()) >= 4]
    seen: set[str] = set()
    for b in all_bullets(draft, include_summary=False):
        lead = normalize(split_lead(b.text)[0])
        if not lead:
            continue
        if lead in seen:
            problems.append(f"lead phrase used twice: '{split_lead(b.text)[0]}'")
        seen.add(lead)
        if any(lead == r or (len(lead.split()) >= 4 and contains_term(r, lead)) for r in reqs):
            problems.append(f"lead phrase copies the job posting: '{split_lead(b.text)[0]}'")
    summary = normalize(draft.summary.text)
    problems += [
        f"summary pastes a job requirement: '{r}'" for r in reqs if contains_term(summary, r)
    ]
    return problems


def check_skills(draft: TailoredResume, ctx: GroundingContext) -> list[RejectedClaim]:
    """Every item in the skills section must appear somewhere in the candidate's sources."""
    evidence = normalize(" ".join(ctx.sources.values()))
    return [
        RejectedClaim(text=item, reason="unsupported_skill: not in the resume")
        for items in draft.skills.values()
        for item in items
        if not contains_term(evidence, normalize(item))
    ]


def check_grounding(draft: TailoredResume, ctx: GroundingContext) -> list[RejectedClaim]:
    """All deterministic grounding failures in a draft."""
    rejected = [r for r in [check_bullet(draft.summary, ctx, whole_resume=True)] if r]
    for bullet in all_bullets(draft, include_summary=False):
        claim = check_bullet(bullet, ctx)
        if claim:
            rejected.append(claim)
    return rejected + check_skills(draft, ctx)


def all_bullets(draft: TailoredResume, include_summary: bool = True) -> Iterator[TailoredBullet]:
    if include_summary:
        yield draft.summary
    for exp in draft.experience:
        yield from exp.bullets
    for proj in draft.projects:
        yield from proj.bullets


# ---------------------------------------------------------------------------------------------
# ATS keyword coverage
# ---------------------------------------------------------------------------------------------


def claimable_keywords(
    job_keywords: list[str], ctx: GroundingContext, declined: list[str]
) -> list[str]:
    """Job keywords the candidate has evidence for (resume or a `yes` answer), minus anything
    the user said no/skip to, so the writer is never pushed to add those."""
    evidence = normalize(" ".join(ctx.sources.values()))
    declined_norm = [normalize(d) for d in declined]
    out: list[str] = []
    for kw in job_keywords:
        k = normalize(kw)
        if not k or k in out or not contains_term(evidence, k):
            continue
        if any(contains_term(d, k) or contains_term(k, d) for d in declined_norm):
            continue
        out.append(k)
    return out


def draft_text(draft: TailoredResume) -> str:
    parts = [b.text for b in all_bullets(draft)]
    parts += [f"{cat} {' '.join(items)}" for cat, items in draft.skills.items()]
    return " ".join(parts)


def ats_coverage(draft: TailoredResume, claimable: list[str]) -> tuple[float, list[str]]:
    """(coverage 0..1, claimable keywords missing from the draft). No claimable keywords -> 1.0."""
    if not claimable:
        return 1.0, []
    text = normalize(draft_text(draft))
    missing = [k for k in claimable if not contains_term(text, k)]
    return round(1 - len(missing) / len(claimable), 3), missing


# ---------------------------------------------------------------------------------------------
# Length estimate
# ---------------------------------------------------------------------------------------------

CHARS_PER_LINE = 95
# PRD said 54 "tuned against the template". With this template's small font the full sample
# master resume estimates to 73 lines and still fits one page with ~4 lines spare, so 76.
LINE_BUDGET = 76
HEADER_LINES = 4  # name (2 lines tall) + two contact lines
SECTION_LINES = 2  # title + rule/spacing


def lines_for(text: str) -> int:
    return max(1, math.ceil(len(text.replace("**", "")) / CHARS_PER_LINE))


def estimate_lines(draft: TailoredResume, master: MasterResume) -> int:
    """ceil(len/95) per bullet + fixed header and section lines (education and achievements are
    copied from the master resume). The real check is the page count in render_pdf."""
    lines = HEADER_LINES + lines_for(draft.summary.text)
    lines += sum(lines_for(f"{c}: {', '.join(i)}") for c, i in draft.skills.items())
    for exp in draft.experience:
        lines += 2 + sum(lines_for(b.text) for b in exp.bullets)
    for proj in draft.projects:
        lines += 1 + sum(lines_for(b.text) for b in proj.bullets)
    lines += 2 * len(master.education)
    lines += sum(lines_for(a.text) for a in master.achievements)
    optional = (draft.experience, draft.projects, master.education, master.achievements)
    sections = 2 + sum(1 for part in optional if part)
    return lines + SECTION_LINES * sections


# ---------------------------------------------------------------------------------------------
# Removing rejected claims (at the revision cap)
# ---------------------------------------------------------------------------------------------


def remove_rejected(
    draft: TailoredResume, rejected: list[RejectedClaim], master: MasterResume
) -> TailoredResume:
    """Drop every rejected bullet and skill. A rejected summary falls back to the candidate's
    own summary."""
    bad = {r.text for r in rejected}
    summary = draft.summary
    if summary.text in bad:
        summary = TailoredBullet(text=master.summary, source_ids=["summary"])
    return draft.model_copy(
        update={
            "summary": summary,
            "experience": [
                e.model_copy(update={"bullets": kept})
                for e in draft.experience
                if (kept := [b for b in e.bullets if b.text not in bad])
            ],
            "projects": [
                p.model_copy(update={"bullets": kept})
                for p in draft.projects
                if (kept := [b for b in p.bullets if b.text not in bad])
            ],
            "skills": {
                cat: kept_items
                for cat, items in draft.skills.items()
                if (kept_items := [i for i in items if i not in bad])
            },
        }
    )


# ---------------------------------------------------------------------------------------------
# Requirement coverage (tailoring)
# ---------------------------------------------------------------------------------------------

# Evidence the writer must cite in a bullet to cover a requirement. Skills lines and achievements
# are always rendered (copied into the PDF), and the summary is free text, so they don't count.
_BULLET_ID_RE = re.compile(r"^(exp\d+|proj\d+)-b\d+$|^uc-\d+$")


def bullet_evidence(match: RequirementMatch) -> list[str]:
    return [i for i in match.evidence_ids if _BULLET_ID_RE.match(i)]


def cited_ids(draft: TailoredResume) -> set[str]:
    return {i for b in all_bullets(draft, include_summary=False) for i in b.source_ids}


def uncovered_requirements(
    draft: TailoredResume, matches: list[RequirementMatch]
) -> list[RequirementMatch]:
    """Matched/partial requirements whose bullet evidence the draft does not cite at all."""
    cited = cited_ids(draft)
    return [
        m
        for m in matches
        if m.status != "missing" and (ev := bullet_evidence(m)) and not cited.intersection(ev)
    ]


def lead_phrase(text: str, limit: int = 70) -> str:
    """'**Built X**: did Y' -> 'Built X' (for the report)."""
    plain = text.replace("**", "")
    head = plain.split(":", 1)[0] if ":" in plain[:limit] else plain
    return head if len(head) <= limit else head[: limit - 1].rstrip() + "…"


def tailoring_map(
    draft: TailoredResume, matches: list[RequirementMatch]
) -> list[dict[str, object]]:
    """For the report: each job requirement and the draft bullets that answer it."""
    bullets = list(all_bullets(draft, include_summary=False))
    rows: list[dict[str, object]] = []
    for m in matches:
        ev = set(m.evidence_ids)
        covered = [lead_phrase(b.text) for b in bullets if ev.intersection(b.source_ids)]
        rows.append(
            {
                "requirement": m.requirement,
                "priority": m.priority,
                "status": m.status,
                "covered_by": covered,
            }
        )
    return rows
