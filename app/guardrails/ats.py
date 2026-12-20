"""Text normalisation shared by the resume search tool and the ATS scorer (Phase 5 adds scoring).

normalize("Built K8s + Postgres APIs") -> "built kubernetes postgresql apis"
"""

import re
from functools import lru_cache
from pathlib import Path

import yaml

SYNONYMS_PATH = Path(__file__).resolve().parents[2] / "data" / "synonyms.yaml"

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
