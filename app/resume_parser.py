"""Turn an uploaded resume PDF into a MasterResume: pypdf extracts text, Gemini structures it.

The result is returned to the user for review (POST /resumes), so they can fix anything the
model got wrong before tailoring.
"""

from io import BytesIO
from pathlib import Path
from typing import Protocol

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.config import Settings
from app.llm import make_chat_model
from app.models import MasterResume, ParsedResume

PROMPT_PATH = Path(__file__).resolve().parents[1] / "templates" / "parse_resume.v1.md"
MAX_RESUME_CHARS = 30_000


class ResumeParseError(ValueError):
    pass


def extract_pdf_text(pdf: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(pdf))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except (PdfReadError, ValueError) as exc:
        raise ResumeParseError("could not read the PDF") from exc
    text = text.strip()
    if not text:
        raise ResumeParseError("the PDF has no extractable text (is it a scanned image?)")
    return text[:MAX_RESUME_CHARS]


class ResumeParser(Protocol):
    async def parse(self, resume_text: str) -> MasterResume: ...


class GeminiResumeParser:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def parse(self, resume_text: str) -> MasterResume:
        model = make_chat_model(self.settings, self.settings.writer_model)
        structured = model.with_structured_output(ParsedResume)
        messages = [
            ("system", PROMPT_PATH.read_text(encoding="utf-8")),
            ("human", f"<resume_text>\n{resume_text}\n</resume_text>"),
        ]
        parsed = await structured.ainvoke(messages)
        if not isinstance(parsed, ParsedResume):
            raise ResumeParseError("the model did not return a resume")
        return parsed.to_master()
