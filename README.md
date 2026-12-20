# Resume Tailor Agent

Give it your resume and a job posting (text or link). It writes a **one-page, ATS-friendly
LaTeX resume tailored to that job**, and it never adds anything your resume doesn't say or that
you haven't confirmed.

A LangGraph agent served by FastAPI. Gemini 2.5 Flash writes and checks the resume, and Tavily
researches the company when a posting is vague. Tectonic compiles the PDF.

## How it works

```
load_inputs → analyze_job → [research_company] → match_requirements → clarify_gaps
            → write_resume ⇄ critique → render_pdf
```

1. **analyze_job** pulls out the title, must-haves and ATS keywords.
2. **research_company** runs only when the posting is vague: at most 2 Tavily searches. If
   search fails, the run carries on without it.
3. **match_requirements** labels each requirement matched, partial or missing. The model uses
   read-only tools (`search_resume`, `get_bullet`) with a budget of 12 tool calls.
4. **clarify_gaps** pauses the run (LangGraph `interrupt`) and asks you about missing
   must-haves. A `yes` needs evidence, and that evidence becomes a citable fact. `no` / `skip`
   keeps the skill off your resume.
5. **write_resume** drafts the resume. Every bullet cites the ids of the resume lines it is
   built from.
6. **critique** checks the draft. Cheap checks run in code first:
   - the cited lines exist;
   - every number and tech term in a bullet appears in its sources;
   - every item in the skills list is on your resume;
   - ATS keyword coverage;
   - a length estimate.

   Then a Gemini judge flags exaggerations ("led" when you "contributed", invented domains).
   A failed draft goes back to the writer with feedback, up to 3 drafts. After that the best
   draft is rendered with the rejected claims removed, and the removals are listed in the
   report.
7. **render_pdf** fills a Jinja LaTeX template (every string escaped) and compiles it with
   Tectonic (`--untrusted`). If the PDF runs past one page, it drops the least relevant bullet
   and tries again.

Outputs: `resume.pdf`, `resume.tex`, and `report.json`. The report holds:
- coverage and the critique of every draft;
- removed claims and warnings;
- tokens and cost per node.

## Quick start

```bash
cp .env.example .env        # add GOOGLE_API_KEY (and TAVILY_API_KEY for research)
docker compose up --build   # http://localhost:8000
```

Open <http://localhost:8000> for the demo page. It asks for only two things: your resume
(PDF, or JSON like `data/sample_resume.json`) and the job link. Every key (Gemini, Tavily) is
read from `.env`. The page shows live progress, asks its questions, and offers the PDF and
`.tex` to download.

Links to pages that need a login or JavaScript can't be read. Use the job's page on the
company's own careers site.

Without Docker: `uv sync`, install [Tectonic](https://tectonic-typesetting.github.io/), then
`make dev`.

## API

With `API_KEYS` empty (the default) no key is needed, and docker compose listens on
127.0.0.1 only. Set `API_KEYS=key1,key2` in `.env` to require an `X-API-Key` header on every
endpoint except `/` and `/health`. Errors look like `{"error": {"code", "message"}}`.

| Method | Path | What it does |
|---|---|---|
| POST | `/resumes` | Store a resume: JSON body, or a PDF upload (`file`) parsed by Gemini |
| GET | `/resumes/{id}` | Read a stored resume |
| POST | `/runs` | Start a run: `{resume_id, job_text}` or `{resume_id, job_url}`. Optional `Idempotency-Key` header |
| GET | `/runs/{id}` | Status, the pending questions, and the report once completed |
| GET | `/runs/{id}/events` | Server-sent events: `progress`, `critique`, `needs_input`, `completed`, `failed` |
| POST | `/runs/{id}/answers` | `{answers: [{question_id, answer: yes/no/skip, evidence?}]}`; 409 if not waiting |
| POST | `/runs/{id}/retry` | Continue a failed run from the node that failed |
| GET | `/runs/{id}/pdf`, `/runs/{id}/tex` | The outputs (404 `not_ready` until completed) |
| GET | `/health` | Checks that Tectonic is installed |

## Safety and reliability

- **No invented content.** The writer cites the source of every bullet. Code checks numbers,
  skills and source ids; the LLM judge then checks wording. A rejected claim never reaches the
  PDF.
- **Untrusted text.** The posting and search results go inside delimited tags, and the tools
  are read-only. Every string is LaTeX-escaped before compiling.
- **SSRF guard.** A job link must be public http(s). Private, loopback and metadata addresses
  are blocked on every redirect hop.
- **Limits.**
  - Gemini and Tavily calls retry 3 times on 429, 5xx and timeouts, following Gemini's
    "retry in N s" hint.
  - 10 runs a minute per API key; `Idempotency-Key` stops duplicate runs.
  - Uploads up to 5 MB; job text 200–20,000 characters.

## Evals

`make eval` runs the 15 postings in `evals/cases.yaml` against the real models:
- strong and partial matches;
- mismatches (Java, React);
- a missing must-have (Go);
- a staff-level posting that tempts inflation;
- a keyword-stuffed posting.

Every question is answered **no**. The script then reads each final PDF's text and checks that
no number or job keyword appears unless it is in the master resume. Results:
[`evals/results/latest.md`](evals/results/latest.md).

## Design choices

Deliberately simple:
- In-memory repositories and LangGraph's `InMemorySaver` instead of Postgres and Redis, so
  runs are lost on restart. Generated files live in `./artifacts/`.
- Progress events are kept in memory too.
- No vector database or embeddings: resume search is keyword plus synonyms.

```
app/
  models/         Pydantic models (resume, job, tailored resume, run, agent state)
  controllers/    FastAPI routers, API-key auth, rate limit, error format
  repositories/   in-memory resumes, runs and events; artifact files
  graph.py        StateGraph wiring;  nodes.py  every node;  runner.py  background runs
  guardrails.py   ATS coverage, grounding, length;  latex.py  template, compile, page fit
  retry.py  url_guard.py  usage.py  tools.py  web_search.py  llm.py  resume_parser.py
templates/        resume.tex.j2 and versioned prompts
static/           index.html demo page
evals/            cases.yaml, run_eval.py, results/
tests/            pytest with a fake LLM: no keys, no network
```

## Development

```bash
make test   # pytest; fake LLM, no keys needed (Tectonic tests skip if it is missing)
make lint   # ruff check, ruff format --check, mypy
```
