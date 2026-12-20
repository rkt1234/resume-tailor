"""render_pdf: fill the LaTeX template, compile with Tectonic, fit to one page, store outputs.

Stores resume.pdf, resume.tex and report.json through the Storage interface under `<run_id>/`.
"""

import asyncio
import json
from typing import Any

from app.agent.deps import AgentDeps
from app.agent.nodes.common import NodeError
from app.agent.schemas import AgentState
from app.render.latex import LatexCompileError, document_from_tailored, render_to_fit


def build_report(state: AgentState, dropped: list[str], warnings: list[str]) -> dict[str, Any]:
    job = state.get("job")
    critiques = state.get("critiques", [])
    last = critiques[-1] if critiques else None
    return {
        "run_id": state["run_id"],
        "job_title": job.title if job else None,
        "company": job.company if job else None,
        "revisions": state.get("revision", 0),
        "ats_coverage": last.ats_coverage if last else None,
        "missing_keywords": last.missing_keywords if last else [],
        "rejected_claims": [r.model_dump() for r in last.rejected_claims] if last else [],
        "requirements": [m.model_dump() for m in state.get("matches", [])],
        "dropped_for_length": dropped,
        "warnings": warnings,
    }


async def render_pdf(state: AgentState, deps: AgentDeps) -> AgentState:
    draft = state.get("best_draft") or state.get("draft")
    if draft is None:
        raise NodeError("no draft to render")
    job = state.get("job")
    doc = document_from_tailored(draft, state["resume"])
    try:
        # Tectonic is a blocking subprocess: run it off the event loop.
        result = await asyncio.to_thread(render_to_fit, doc, job.keywords if job else [])
    except LatexCompileError as exc:
        raise NodeError(f"LaTeX compile failed: {exc}") from exc

    report = build_report(state, result.dropped, result.warnings)
    run_id = state["run_id"]
    artifacts = {
        "pdf": deps.storage.put(f"{run_id}/resume.pdf", result.pdf),
        "tex": deps.storage.put(f"{run_id}/resume.tex", result.tex.encode()),
        "report": deps.storage.put(f"{run_id}/report.json", json.dumps(report, indent=2).encode()),
    }
    return {"artifacts": artifacts, "events": [f"render_pdf: {result.pages} page(s)"]}
