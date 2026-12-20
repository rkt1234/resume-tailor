import pytest

from app.render.latex import Tex, format_inline, latex_escape, latex_url


@pytest.mark.parametrize(
    ("raw", "escaped"),
    [
        ("R&D", r"R\&D"),
        ("40%", r"40\%"),
        ("$5", r"\$5"),
        ("C#", r"C\#"),
        ("snake_case", r"snake\_case"),
        ("{x}", r"\{x\}"),
        ("~home", r"\textasciitilde{}home"),
        ("x^2", r"x\textasciicircum{}2"),
        ("a\\b", r"a\textbackslash{}b"),
    ],
)
def test_each_special_character_is_escaped(raw: str, escaped: str) -> None:
    assert latex_escape(raw) == escaped


def test_injection_attempt_is_neutralised() -> None:
    out = latex_escape(r"\input{/etc/passwd} \immediate\write18{rm -rf /}")
    assert "\\input{" not in out
    assert "\\write18{" not in out
    assert out.startswith(r"\textbackslash{}input\{")


def test_newlines_collapse_to_spaces() -> None:
    assert latex_escape("line one\n\nline   two") == "line one line two"


def test_format_inline_bolds_after_escaping() -> None:
    out = format_inline("**Cut cost by 30%**: used R&D")
    assert out == r"\textbf{Cut cost by 30\%}: used R\&D"
    assert isinstance(out, Tex)


def test_format_inline_drops_unbalanced_markers() -> None:
    assert format_inline("**open only") == "open only"


def test_format_inline_cannot_smuggle_commands_through_bold() -> None:
    out = format_inline(r"**\input{x}**")
    assert out == r"\textbf{\textbackslash{}input\{x\}}"


@pytest.mark.parametrize(
    "url",
    ["https://leetcode.com/example_user/", "mailto:a@b.com", "http://x.io/a~b"],
)
def test_safe_urls_pass(url: str) -> None:
    assert latex_url(url) == url


def test_url_percent_and_hash_are_escaped() -> None:
    assert latex_url("https://x.io/a%20b#top") == r"https://x.io/a\%20b\#top"


@pytest.mark.parametrize(
    "url", ["javascript:alert(1)", "https://x.io/}{\\input", "https://x.io/a b", "ftp://x"]
)
def test_unsafe_urls_are_rejected(url: str) -> None:
    assert latex_url(url) is None
