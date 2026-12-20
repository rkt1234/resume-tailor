# Resume Tailor Agent — rules for Claude Code

Source of truth: `Resume Tailor Agent — Product & Technical PRD.pdf` (repo root; there is no PRD.md),
EXCEPT where the user simplified it (see "User decisions"). Re-read this file before a new phase.

## What it is
User gives a resume + a job (text or URL). A LangGraph agent served by FastAPI produces a one-page,
ATS-friendly LaTeX PDF tailored to that job, never inventing anything the candidate hasn't confirmed.
Gemini is the LLM, Tavily does company research.

## User decisions (override the PRD)
- KEEP IT SIMPLE. Layout is model / controller / repository only; no other folders in `app/`.
- NO PostgreSQL, NO Redis, NO vector DB, NO embeddings, NO Alembic. Storage is IN MEMORY
  (runs lost on restart — accepted). LangGraph uses `InMemorySaver`. Files go to `./artifacts/`.
- Models: `gemini-2.5-flash` for writer and critic (2.5-pro closed to new users).
- NO LangSmith (not on the resume, not needed). Phase 7 skips the LangSmith toggle.
- Proceed without asking for approval; only stop to ask for API keys. One ask at a time.

## Layout
```
app/
  main.py            app factory: wires repositories, graph (InMemorySaver), runner
  config.py, log.py  pydantic-settings; structlog JSON logs
  models/            ALL Pydantic models: resume.py, job.py, tailored.py, state.py (AgentState), run.py
                     import everything via `from app.models import X`
  controllers/       FastAPI routers: page_, health_, resume_, run_controller.py; auth.py (X-API-Key);
                     rate_limit.py (in-memory, per key);
                     errors.py ({"error": {"code", "message"}})
  repositories/      resume_repository.py, run_repository.py (in-memory dicts),
                     artifact_repository.py (files under ./artifacts/<run_id>/),
                     event_repository.py (SSE progress events per run, in memory)
  graph.py           StateGraph wiring + node wrapper (logs, NodeFailure)
  nodes.py           every node: load_inputs, analyze_job, research_company, match_requirements,
                     clarify_gaps, write_resume, render_pdf (+ critique in Phase 5)
  runner.py          background asyncio tasks; start / resume after interrupt
  deps.py            AgentDeps passed to nodes (settings, chat factory, repos, web search)
  llm.py, tools.py, web_search.py, resume_parser.py, guardrails.py, latex.py
  retry.py (3 retries on 429/5xx/timeout), url_guard.py (SSRF), usage.py (tokens + cost)
evals/               cases.yaml (15 postings), run_eval.py (real models), results/latest.md
static/index.html    demo page (GET /): form, live SSE progress, question form, PDF download
templates/           resume.tex.j2 (Jinja delims ((* *)) ((( ))) ((= =))) + versioned *.md prompts
data/                synonyms.yaml, sample_resume.json, sample_job.txt, sample_job_vague.txt
tests/               flat test_*.py; fakes.py (FakeChatModel); graph_fixtures.py
```

## Graph
`load_inputs → analyze_job → (should_research) → [research_company] → match_requirements →
clarify_gaps (interrupt) → write_resume ↔ critique (route_after_critique, Phase 5) → render_pdf`.
thread_id = run_id.

## Guardrail thresholds
- Pass = ATS coverage ≥ 0.75 (of keywords the candidate can claim) AND zero rejected claims AND
  est. length ≤ LINE_BUDGET (76: PRD said 54, retuned to this template; full sample = 73).
- MAX_REVISIONS=3; at cap render best draft with rejected bullets removed + report.warnings.
- Tailoring checks (critique fails on them): every matched/partial requirement's exp/proj/uc
  evidence must be cited by a bullet (uncovered_requirements); lead phrases unique and never a
  pasted requirement line; summary never pastes a requirement (copied_phrases). Bold lead
  phrases skip the tech-term check; the judge (judge_claims.v2, quotes `support`) checks them.
- ATS coverage only counts claimable keywords, so it is ~100% when the resume already fits:
  it does NOT measure tailoring. report.tailoring maps each requirement to its bullets.
- MAX_TOOL_CALLS=12 per run; `run_tool_loop` counts EVERY call (unknown tools too).
- Tavily: max 2 searches, depth basic, max_results 5, cached 24 h in memory; failure → continue.
- clarify_gaps: missing must-haves only, max 5 questions; `yes` needs evidence ≤ 300 chars.
- Length estimate: ceil(len(text)/95) per bullet + fixed lines (guardrails.estimate_lines).
- Grounding: source ids exist; numbers (7K == 7,000) and tech terms must be in the cited sources;
  the summary is checked against the whole resume; skills items must exist. Then the LLM judge
  (templates/judge_claims.v1.md) labels survivors; best draft = fewest rejected, then ATS.
- render_pdf: >1 page → drop lowest-relevance bullet (never last of a role), max 4 times.
- Job text 200–20,000 chars else 422. URL fetch timeout 10 s. Max upload 5 MB.
- Job URLs: public http(s) only, every redirect hop checked (url_guard); else 422 unsafe_url.
- RUNS_PER_MINUTE=10 per API key; Idempotency-Key on POST /runs; POST /runs/{id}/retry
  continues a failed run from its failed node (graph input None).
- Every string into LaTeX goes through `latex_escape()`; Tectonic `--untrusted`, 30 s timeout.

## Conventions
- Bullet text may contain `**bold**`; strip with `strip_markup` before keyword matching.
- Citable ids: `exp{N}-b{M}`, `proj{N}-b{M}`, `ach-{N}`, `summary`, `skills-<slug>`, `uc-{N}`.
- LLM-facing schemas avoid dicts (`ResumeDraft`, `ParsedResume`); code copies role headers.
- New state models go in `CHECKPOINT_TYPES` (models/state.py) — the checkpointer allowlist.
- Untrusted text goes inside `<job_posting>` / `<search_results>` tags; tools are read-only.
- Sample postings use fictional companies verified not to exist (Zentrovale Dynamics, Orbequill
  Systems). Never put a real company in a fake posting.

## Working rules
- Never commit secrets (.env is gitignored). Tests use the fake LLM and need no keys.
- Never invent resume content; `data/sample_resume.json` is parsed from `Ravikant_Tiwari.pdf`.
- Small readable functions; the user must be able to explain every file.
- Per phase: build + tests → `make lint test` green → check "Done when" → explain → commit
  `phase N: <summary>`.
