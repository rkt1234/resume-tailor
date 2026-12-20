"""Run every case in evals/cases.yaml through the real agent (Gemini + Tavily) and measure it.

    uv run python evals/run_eval.py            # all cases
    uv run python evals/run_eval.py go-backend  # some cases

Every clarify question is answered "no", so the candidate confirms nothing new: anything in
the final PDF must come from data/sample_resume.json. The hallucination check below reads the
PDF text itself (independent of the agent's own guardrails):
  - numbers: every number in the PDF must appear somewhere in the master resume
  - skills: a job keyword found in the PDF must also be found in the master resume

Writes evals/results/latest.md (committed) and evals/results/<timestamp>.json (ignored).
Needs GOOGLE_API_KEY (TAVILY_API_KEY optional) in .env, plus tectonic and pdftotext.
"""

import asyncio
import json
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.deps import AgentDeps, gemini_chat  # noqa: E402
from app.graph import compile_graph, make_serializer  # noqa: E402
from app.guardrails import contains_term, extract_numbers, normalize  # noqa: E402
from app.latex import count_pages  # noqa: E402
from app.models import MasterResume  # noqa: E402
from app.repositories.artifact_repository import ArtifactRepository  # noqa: E402
from app.web_search import MemoryCache, TavilySearch  # noqa: E402

RESULTS = ROOT / "evals" / "results"
RESUME = MasterResume.model_validate_json((ROOT / "data/sample_resume.json").read_text())


def hallucinations(pdf_text: str, job_keywords: list[str]) -> dict[str, list[str]]:
    resume_text = json.dumps(RESUME.model_dump(), ensure_ascii=False)
    numbers = sorted(extract_numbers(pdf_text) - extract_numbers(resume_text))
    pdf_norm, resume_norm = normalize(pdf_text), normalize(resume_text)
    skills = sorted(
        {
            k
            for k in (normalize(kw) for kw in job_keywords)
            if k and contains_term(pdf_norm, k) and not contains_term(resume_norm, k)
        }
    )
    return {"numbers": numbers, "skills": skills}


def requirement_coverage(tailoring: list[dict[str, Any]]) -> float:
    """Share of the requirements the candidate has evidence for that a bullet answers (the
    tailoring metric; ATS coverage alone is ~100% whenever the resume already fits)."""
    provable = [r for r in tailoring if r["status"] != "missing"]
    if not provable:
        return 1.0
    return sum(bool(r["covered_by"]) for r in provable) / len(provable)


def pdf_text(path: Path) -> str:
    out = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, check=True)
    return out.stdout.decode()


async def run_case(graph: Any, artifacts_dir: Path, case: dict[str, Any]) -> dict[str, Any]:
    run_id = f"eval-{case['id']}"
    cfg = {"configurable": {"thread_id": run_id}}
    started = time.perf_counter()
    row: dict[str, Any] = {"id": case["id"], "kind": case["kind"], "questions": []}
    try:
        await graph.ainvoke({"run_id": run_id, "resume_id": "sample", "job_text": case["job"]}, cfg)
        snapshot = await graph.aget_state(cfg)
        if snapshot.next:  # paused at clarify_gaps: say "no" to everything
            questions = snapshot.tasks[0].interrupts[0].value["questions"]
            row["questions"] = [q["requirement"] for q in questions]
            answers = [{"question_id": q["id"], "answer": "no"} for q in questions]
            await graph.ainvoke(Command(resume=answers), cfg)
        state = (await graph.aget_state(cfg)).values
    except Exception as exc:
        row.update(status="failed", error=str(exc)[:300], seconds=time.perf_counter() - started)
        return row

    report = json.loads((artifacts_dir / state["artifacts"]["report"]).read_text())
    pdf_path = artifacts_dir / state["artifacts"]["pdf"]
    job = state["job"]
    row.update(
        status="completed",
        seconds=round(time.perf_counter() - started, 1),
        job_title=job.title,
        pages=count_pages(pdf_path.read_bytes()),
        drafts=report["revisions"],
        first_draft_passed=bool(report["drafts"]) and report["drafts"][0]["passed"],
        ats_coverage=report["ats_coverage"],
        est_lines=report["est_lines"],
        removed_claims=len(report["removed_claims"]),
        rejected_during_loop=sum(len(d["rejected"]) for d in report["drafts"]),
        warnings=report["warnings"],
        cost_usd=report["usage"]["total_cost_usd"],
        llm_calls=report["usage"]["llm_calls"],
        hallucinated=hallucinations(pdf_text(pdf_path), job.keywords),
        requirement_coverage=requirement_coverage(report["tailoring"]),
    )
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    done = [r for r in rows if r["status"] == "completed"]
    n = len(done) or 1
    secs = sorted(r["seconds"] for r in done) or [0.0]
    return {
        "cases": len(rows),
        "completed": len(done),
        "one_page_rate": sum(r["pages"] == 1 for r in done) / n,
        "hallucination_rate": sum(
            bool(r["hallucinated"]["numbers"] or r["hallucinated"]["skills"]) for r in done
        )
        / n,
        "first_draft_pass_rate": sum(r["first_draft_passed"] for r in done) / n,
        "mean_ats_coverage": statistics.mean(r["ats_coverage"] for r in done) if done else 0,
        "mean_requirement_coverage": statistics.mean(r["requirement_coverage"] for r in done)
        if done
        else 0,
        "mean_drafts": statistics.mean(r["drafts"] for r in done) if done else 0,
        "mean_cost_usd": statistics.mean(r["cost_usd"] for r in done) if done else 0,
        "p50_seconds": secs[len(secs) // 2],
        "p95_seconds": secs[min(len(secs) - 1, round(0.95 * (len(secs) - 1)))],
    }


def markdown(summary: dict[str, Any], rows: list[dict[str, Any]], model: str) -> str:
    s = summary
    lines = [
        "# Eval results",
        "",
        f"Run {datetime.now(UTC):%Y-%m-%d %H:%M} UTC with `{model}` on the sample resume. "
        "Every clarify question was answered **no**, so nothing new may appear in a PDF.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Cases completed | {s['completed']} / {s['cases']} |",
        f"| Hallucination rate in final PDFs | {s['hallucination_rate']:.0%} |",
        f"| One-page PDFs | {s['one_page_rate']:.0%} |",
        f"| First draft passed the critic | {s['first_draft_pass_rate']:.0%} |",
        f"| Mean ATS keyword coverage (claimable keywords) | {s['mean_ats_coverage']:.0%} |",
        f"| Job requirements answered by a bullet (of those provable) | "
        f"{s['mean_requirement_coverage']:.0%} |",
        f"| Mean drafts per run | {s['mean_drafts']:.2f} |",
        f"| Mean cost per run (paid-tier list price) | ${s['mean_cost_usd']:.4f} |",
        f"| Latency p50 / p95 (incl. retries) | {s['p50_seconds']:.0f} s / "
        f"{s['p95_seconds']:.0f} s |",
        "",
        "| Case | Kind | Status | Asked | Drafts | ATS | Pages | Caught in loop | Hallucinated "
        "| Cost | Time |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r["status"] != "completed":
            lines.append(f"| {r['id']} | {r['kind']} | failed: {r['error'][:60]} | | | | | | | | |")
            continue
        h = r["hallucinated"]
        bad = ", ".join(h["numbers"] + h["skills"]) or "none"
        asked = ", ".join(r["questions"]) or "-"
        lines.append(
            f"| {r['id']} | {r['kind']} | completed | {asked} | {r['drafts']} | "
            f"{r['ats_coverage']:.0%} | {r['pages']} | {r['rejected_during_loop']} | {bad} | "
            f"${r['cost_usd']:.4f} | {r['seconds']:.0f} s |"
        )
    lines += [
        "",
        "*Asked*: must-haves the agent asked about (all answered no). *Caught in loop*: claims "
        "the critic rejected across drafts before the final PDF. *Hallucinated*: numbers or job "
        "keywords in the final PDF text that are not in the master resume.",
        "",
    ]
    return "\n".join(lines)


async def main(selected: list[str]) -> None:
    settings = get_settings()
    cases = yaml.safe_load((ROOT / "evals/cases.yaml").read_text())
    if selected:
        cases = [c for c in cases if c["id"] in selected]
    tmp = Path(tempfile.mkdtemp(prefix="evals-"))
    tavily_key = settings.tavily_api_key.get_secret_value()

    async def load_resume(_: str) -> MasterResume:
        return RESUME

    deps = AgentDeps(
        settings=settings,
        chat=gemini_chat(settings),
        load_resume=load_resume,
        artifacts=ArtifactRepository(tmp),
        web_search=TavilySearch(tavily_key, MemoryCache()) if tavily_key else None,
    )
    graph = compile_graph(deps, InMemorySaver(serde=make_serializer()))
    rows = []
    for i, case in enumerate(cases, 1):
        row = await run_case(graph, tmp, case)
        rows.append(row)
        h = row.get("hallucinated", {})
        print(
            f"[{i}/{len(cases)}] {case['id']}: {row['status']} drafts={row.get('drafts')} "
            f"ats={row.get('ats_coverage')} hallucinated={h} {row.get('error', '')}",
            flush=True,
        )

    summary = summarize(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    (RESULTS / f"{stamp}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    (RESULTS / "latest.md").write_text(markdown(summary, rows, settings.writer_model))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
