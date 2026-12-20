import json
import shutil
from io import BytesIO
from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from pypdf import PdfWriter

from app.agent.schemas import MasterResume
from app.render.latex import compile_pdf, document_from_master, render_tex
from tests.api.conftest import requires_services
from tests.conftest import AUTH

pytestmark = [pytest.mark.integration, requires_services]

SAMPLE = json.loads(
    (Path(__file__).resolve().parents[2] / "data" / "sample_resume.json").read_text()
)


class FakeParser:
    """Stands in for Gemini: records the extracted text and returns the sample resume."""

    def __init__(self) -> None:
        self.seen_text = ""

    async def parse(self, resume_text: str) -> MasterResume:
        self.seen_text = resume_text
        return MasterResume.model_validate(SAMPLE)


@pytest.fixture(scope="module")
def sample_pdf() -> bytes:
    if shutil.which("tectonic") is None:
        pytest.skip("tectonic missing")
    return compile_pdf(render_tex(document_from_master(MasterResume.model_validate(SAMPLE))))


async def test_create_and_fetch_json_resume(live_client: AsyncClient) -> None:
    resp = await live_client.post("/resumes", json=SAMPLE, headers=AUTH)
    assert resp.status_code == 201
    body = resp.json()
    assert body["resume"]["name"] == "Ravikant Tiwari"

    got = await live_client.get(f"/resumes/{body['id']}", headers=AUTH)
    assert got.status_code == 200
    assert got.json() == body


async def test_resumes_require_api_key(live_client: AsyncClient) -> None:
    assert (await live_client.post("/resumes", json=SAMPLE)).status_code == 401
    assert (await live_client.get("/resumes/whatever")).status_code == 401


async def test_unknown_or_malformed_id_is_404(live_client: AsyncClient) -> None:
    for rid in ("00000000-0000-0000-0000-000000000000", "not-a-uuid"):
        resp = await live_client.get(f"/resumes/{rid}", headers=AUTH)
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "not_found"


async def test_invalid_json_resume_is_422(live_client: AsyncClient) -> None:
    resp = await live_client.post("/resumes", json={"name": "x"}, headers=AUTH)
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "validation_error"


async def test_pdf_upload_is_parsed_and_stored(
    live_app: FastAPI, live_client: AsyncClient, sample_pdf: bytes
) -> None:
    parser = FakeParser()
    live_app.state.resume_parser = parser
    files = {"file": ("resume.pdf", sample_pdf, "application/pdf")}
    resp = await live_client.post("/resumes", files=files, headers=AUTH)
    assert resp.status_code == 201
    assert "7K mandate setups daily" in parser.seen_text
    stored = await live_client.get(f"/resumes/{resp.json()['id']}", headers=AUTH)
    assert stored.status_code == 200


async def test_pdf_without_text_is_422(live_app: FastAPI, live_client: AsyncClient) -> None:
    live_app.state.resume_parser = FakeParser()
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buf = BytesIO()
    writer.write(buf)
    files = {"file": ("blank.pdf", buf.getvalue(), "application/pdf")}
    resp = await live_client.post("/resumes", files=files, headers=AUTH)
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "unparseable_resume"


async def test_non_pdf_upload_is_415(live_app: FastAPI, live_client: AsyncClient) -> None:
    live_app.state.resume_parser = FakeParser()
    files = {"file": ("resume.txt", b"hello", "text/plain")}
    resp = await live_client.post("/resumes", files=files, headers=AUTH)
    assert resp.status_code == 415


async def test_upload_over_5mb_is_413(live_app: FastAPI, live_client: AsyncClient) -> None:
    live_app.state.resume_parser = FakeParser()
    big = b"%PDF" + b"0" * (5 * 1024 * 1024)
    resp = await live_client.post("/resumes", files={"file": ("big.pdf", big)}, headers=AUTH)
    assert resp.status_code == 413


async def test_pdf_upload_without_gemini_key_is_503(
    live_client: AsyncClient, sample_pdf: bytes
) -> None:
    files = {"file": ("resume.pdf", sample_pdf, "application/pdf")}
    resp = await live_client.post("/resumes", files=files, headers=AUTH)
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "llm_not_configured"
