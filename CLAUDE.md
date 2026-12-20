# Resume Tailor Agent — rules for Claude Code

Source of truth: `Resume Tailor Agent — Product & Technical PRD.pdf` (repo root; there is no PRD.md).
Re-read this file and the PRD before starting a new phase.

## What it is
A LangGraph agent served by FastAPI: takes a job posting + master resume, produces a one-page,
ATS-friendly LaTeX PDF tailored to the job, never inventing anything the candidate hasn't confirmed.
Gemini is the LLM, Tavily does company research.

## Tech stack (do not add deps outside this list without asking)
- Python 3.12, `uv` for dependencies
- FastAPI + Uvicorn, Pydantic v2, pydantic-settings
- LangGraph (`StateGraph`, `interrupt`, `Command`) + `langchain-google-genai`
- LLM: `gemini-2.5-flash` for WRITER_MODEL and CRITIC_MODEL (`gemini-2.5-pro` is closed to new
  users; 3.x flash models were 20-70s per call when checked 2026-12-20). No embeddings (see below).
- Tavily (web search), Redis 7 (pub/sub progress + cache), PostgreSQL 16 + SQLAlchemy 2 async + Alembic (asyncpg)
- `langgraph-checkpoint-postgres` (`AsyncPostgresSaver`)
- Jinja2 LaTeX template + Tectonic; `pypdf` for page count
- httpx + trafilatura (job URL fetch), tenacity (retries), structlog (JSON logs), LangSmith (optional)
- Tests: pytest, pytest-asyncio. Lint: ruff, mypy. Docker multi-stage + docker compose. GitHub Actions.

## Folder structure
```
app/main.py            FastAPI app, lifespan (DB pool, checkpointer.setup())
app/config.py          pydantic-settings
app/api/               resumes.py, runs.py, health.py, deps.py (auth, rate limit)
app/agent/graph.py     StateGraph build + compile(checkpointer=...)
app/agent/schemas.py   ALL Pydantic models + AgentState (TypedDict)
app/agent/nodes/       one file per node
app/agent/tools.py     search_resume, get_section, get_bullet, tavily_search
app/agent/prompts/     *.md prompt templates, versioned
app/agent/llm.py       model factory, retries, usage logging
app/guardrails/        ats.py, grounding.py, length.py
app/render/latex.py    escape, compile, page fit
app/runner.py          background run/resume tasks, status updates, SSE publish
app/storage.py         LocalStorage, S3Storage (Storage interface)
app/db/                models.py, session.py, alembic/
templates/resume.tex.j2   Jinja delimiters ((* *)) and ((( )))
static/index.html      minimal demo UI (vanilla JS + EventSource)
data/                  synonyms.yaml, sample_resume.json, sample_job.txt
evals/                 cases/, run_eval.py, results/
tests/                 unit/, graph/, api/, render/
```

## Graph nodes (exact names)
`load_inputs` → `analyze_job` → (`should_research` edge) → `research_company`? → `match_requirements`
→ `clarify_gaps` (interrupt) → `write_resume` ↔ `critique` (`route_after_critique` edge) → `render_pdf`.
thread_id = run_id. Postgres checkpointer.

## Guardrail thresholds
- Pass = ATS coverage ≥ 0.75 (ATS_THRESHOLD) AND zero rejected claims AND est. length ≤ 54 lines.
- MAX_REVISIONS=3; at cap: render best draft, remove rejected bullets, add report.warnings.
- MAX_TOOL_CALLS=12 per run (enforced in code). Tavily: max 2 searches, depth basic, max_results 5, cached 24h.
- clarify_gaps: max 5 questions per interrupt; `yes` needs evidence ≤ 300 chars.
- Length estimate: ceil(len(text)/95) per bullet + fixed header/section lines; budget 54.
- render_pdf: if >1 page drop lowest-relevance bullet (never last of a role), max 4 retries.
- Job text 200–20,000 chars else 422. URL fetch timeout 10s, SSRF guard. Max upload 5 MB.
- Rate limit: 10 run creations / key / hour → 429. Tectonic compile timeout 30s, shell-escape off.
- Every string into LaTeX goes through `latex_escape()`.

## Data conventions (decided in Phase 1)
- Bullet text may contain `**bold**` (mirrors the real resume). Renderer escapes first, then bolds.
  Strip `**` before keyword matching (`strip_markup`).
- Schema additions beyond the PRD: `Experience.tech`, `Project.tech/link`, `Education.details`,
  `MasterResume.achievements` (Bullet section "achievement") — the real resume has these.
- Citable ids: `exp{N}-b{M}`, `proj{N}-b{M}`, `ach-{N}`, `summary`, `skills-<slug>` (see `iter_bullets`).
- PDF upload parsing: LLM fills `ParsedResume` (lists, no dicts); code assigns ids via `to_master()`.
- Tectonic is XeTeX: `\pdfgentounicode` is guarded with `\ifdefined` (XeTeX emits Unicode natively).
- `make test` starts the compose `test` profile (Postgres :55432, Redis :56379); `make test-unit` needs nothing.

## Decisions in Phase 2
- NO embeddings (user decision 2026-12-20): `search_resume` = keyword overlap after synonym
  normalisation (`app/guardrails/ats.py` + `data/synonyms.yaml`). No `bullet_embeddings` table.
- Nodes are `async def node(state, deps)`; `app/agent/deps.py` `AgentDeps` carries settings, chat
  factory, resume loader, storage. Tests swap `deps.chat` for `tests/fakes.py` `FakeChatModel`.
- Every node is wrapped (graph.py `_wrap`): logs run_id/node/duration_ms, raises `NodeFailure(node)`.
- LLM-facing schemas avoid dicts (`ResumeDraft`, `ParsedResume`); code converts and copies headers.
- Checkpointer serde allowlist = `CHECKPOINT_TYPES` in schemas.py — add new state models there.
- Header contact order is fixed in code (jsonb loses key order).

## Decisions in Phase 3
- Tavily via plain httpx (`app/agent/web_search.py`, no tavily SDK); Redis cache 24 h keyed by
  sha256 of the normalised query. `research_company` = Gemini calling `tavily_search` (max 2,
  enforced by `run_tool_loop`). Missing key / Tavily error -> continue without research.
- `run_tool_loop` counts EVERY requested call (unknown tools too) and caps model turns.
- `CompanyContext.sources` are validated http(s) URLs stored as str (checkpointer can't
  serialise pydantic Url). Sources not returned by the searches are dropped.
- Sample postings use fictional company names checked against web search to not exist
  (Zentrovale Dynamics, Orbequill Systems). Never put a real company in a fake posting.

## API
All endpoints except `/health` need `X-API-Key`. Errors: `{"error": {"code": "...", "message": "..."}}`.

## Working rules
- Follow the PRD exactly; use its schema names, node names, file paths.
- Never commit secrets; never put keys in code/tests/logs. Tests use the fake LLM, no keys.
- Never invent resume content. `data/sample_resume.json` is parsed from `Ravikant_Tiwari.pdf`.
- Do not create `docs/` or copies of the PRD/resume.
- Small readable functions; user must be able to explain every file.
- Per phase: build + tests → `make lint test` green → check "Done when" → explain → commit `phase N: <summary>`.
- User preference: proceed without asking for approval; only stop to ask for API keys / AWS details.
  Never ask for keys in chat — user puts them in `.env`.
