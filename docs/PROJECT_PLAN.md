# TalentForge: project plan and status

Hackathon: AgentForge 2026, Theme 1 (AI-Powered Talent and Workforce Platforms).
Deadline: 4 December 2026, 11:59 PM IST. Individual project. Keep the repo private until it ends.

## Where we are (read this first in a new chat)

### Rules from the user
- Commit once, at the end. No commits before that.
- Ask before changing Neon or Qdrant, or doing anything destructive. Never paste secrets.
- Keep LLM calls and tokens low. Use cheap or free models.
- Work order for every step: try it in `notebooks/workbench.ipynb` first, then move it into `src/`.
- No automated tests. The user tests through the UI.
- Use LangChain components wherever one exists.
- Email (SMTP + .ics) is the last phase.

### Commands (PowerShell)
- Backend: `uv run python -m uvicorn talentforge.main:app --port 8000` (from `talentforge/`)
- UI: `npm run dev` in `talentforge/frontend`, then open http://localhost:5173
- Index the base resumes without resetting Qdrant: `uv run python -m talentforge.ingest`
  The README's five-minute demo includes the job description and click sequence.
- Search from the terminal: `uv run python -m talentforge.discover "senior backend engineer"`
- Make the synthetic resumes again: `uv run python -m talentforge.synthetic` (cached, so it is free)
- Database setup (migrations, LangGraph tables, candidates): `uv run python -m talentforge.db.seed`
- Checks: `uv run python -m ruff check src migrations`, `uv run python -m mypy`
- "Port already in use" means an old copy is running:
  `Get-NetTCPConnection -LocalPort 8000 -State Listen | % { Stop-Process -Id $_.OwningProcess -Force }`
- Use `uv run python -m <tool>`; plain `uv run mypy` fails on this machine. `uv add` sometimes fails
  with "Access is denied" the first time; run it again. The terminal often hides output, so write it to
  a file.

### State of the data
- **Model credits:** the free allowance was exhausted on 29 Nov. Check the current balance before
  rehearsing; indexing the demo and checking dense retrieval do not test model credit.
- **Resumes:** 100 synthetic resumes in `data/synthetic/` (`specs.json`, `text/`, `pdf/`). 10 roles x
  5 levels x 2 batches: backend, frontend, data scientist, data analyst, DevOps, HR, accountant,
  sales, digital marketing, UX. All names, emails and companies are fictional; phones use 555-01xx.
  Written by `google/gemini-2.5-flash-lite` for about $0.02 in total.
- **Qdrant Cloud:** reached on port 443 (`qdrant_port`; this network started resetting 6333 on
  29 Nov). The 2 Dec demo snapshot of `resume_chunks_v2` had 581 chunks: 533 benchmark chunks
  plus 48 from 12 fictional AI profiles (dense, 384 dims, cosine). These profiles are demo
  fixtures, not additional benchmark labels.
- **Neon (Postgres):** new schema at Alembic `0001_initial`: `candidates` (112 in the demo snapshot,
  with contact details), `jobs` (title, description, scorecard as JSONB, status), `job_candidates`
  (stage and discovery scores per job), `llm_usage` (token and cost ledger), plus LangGraph's
  checkpoint tables. The old tables were moved, not dropped, to the `legacy` schema in Neon (the
  JSON and file backups made on 29 Nov were deleted on 30 Nov).
- **Kaggle data:** `C:\Users\220789\project\kaggle\archive`, outside the repo, no longer used.

### What works (tested through the UI and the API)
1. **Ingestion** (`src/talentforge/ingestion/`): `PyMuPDFLoader`, ftfy repair, PII masking (emails,
   phones, URLs, names), section and job-entry chunking with `MarkdownHeaderTextSplitter` +
   `RecursiveCharacterTextSplitter` (900 characters, 100 overlap), "title | section" prefix.
2. **Indexing** (`src/talentforge/indexing/`): bge-small through `FastEmbedEmbeddings`, stored with
   `QdrantVectorStore`. Stable point IDs, so re-indexing overwrites instead of duplicating.
3. **Discovery** (`src/talentforge/retrieval/`): dense retriever (top 200 chunks), then
   `JevBlendReranker` inside a `ContextualCompressionRetriever`. Jev scores the top 20 candidates
   from their best 3 chunks; final score 0.7 x fit/4 + 0.3 x dense position. Retries on 408, 429 and
   5xx. If Jev fails, the candidate keeps its dense position.
4. **API** (`src/talentforge/main.py`, `api/`): `GET /api/health`, `POST /api/discover`.
5. **UI** (`frontend/`, React + Vite): search box, example queries, ranked cards with Jev fit,
   movement from the dense rank, and the passages Jev judged. Shows Jev calls, tokens and cost.

One search: 20 Jev calls, about 14,500 input tokens, about $0.0006, about 2.3 seconds.

## Decisions and the evidence behind them

All measured in `notebooks/workbench.ipynb` on the synthetic resumes. Ground truth comes from the
specs, so we know who should match each query.

| Decision | Choice | Evidence |
|---|---|---|
| Data | 100 synthetic resumes from specs | Kaggle had only a category label (no real fit), messy categories and leaking names. The Hugging Face fit dataset reuses every test resume in training. |
| Chunking | Sections + job entries, LangChain recursive splitter for size | On 300 Kaggle resumes, semantic chunking gave the same scores (p@5 0.777 vs 0.780) and was 3,000 times slower (669 s vs 0.2 s). `langchain-experimental` is being sunset. |
| Embeddings | bge-small, local | Free, no rate limit, fast. Good enough with the title prefix. |
| First stage | Dense only | 28 harder queries, nDCG@10 vs dense: sparse -0.076 (a real loss), hybrid -0.002, cross-encoder +0.013 (not proven, and +1.2 s per search). |
| Second stage | Jev blend on the top 20 | Harder queries: p@5 0.893 -> 0.950, nDCG@10 0.950 -> 0.968. Never worse than dense on any query type. Jev alone was less reliable (MRR 1.00 -> 0.95). |

Results tables (for the README):

30 role queries:

| Strategy | p@5 | recall@10 | nDCG@10 | ms/query |
|---|---|---|---|---|
| dense | 0.947 | 0.980 | 0.981 | 16 |
| sparse (BM25) | 0.947 | 1.000 | 0.995 | 4 |
| dense + sparse (RRF) | 0.967 | 1.000 | 0.996 | 16 |
| dense + cross-encoder | 0.980 | 1.000 | 0.999 | 1,755 |
| dense -> Jev blend | 0.980 | 1.000 | 0.993 | ~1,600 live |

28 harder queries (shared skills, seniority, plain language, neighbouring roles):

| Strategy | p@5 | recall@10 | nDCG@10 |
|---|---|---|---|
| dense | 0.893 | 0.968 | 0.950 |
| sparse (BM25) | 0.771 | 0.904 | 0.874 |
| dense + sparse (RRF) | 0.900 | 0.979 | 0.948 |
| dense + cross-encoder | 0.871 | 0.989 | 0.963 |
| dense -> Jev | 0.921 | 0.950 | 0.934 |
| **dense -> Jev blend** | **0.950** | **0.968** | **0.968** |

Caveat for the README: the resumes are synthetic and each role has its own vocabulary, so all scores
are high. The harder queries are where the differences show.

## Mandatory requirements and how we meet them

| # | Requirement | Status | Plan |
|---|---|---|---|
| 1 | LangGraph as the core | Done | Screening graph and outreach graph (`Send` fan-out, `interrupt()`, Postgres checkpointer); the Interview agent is a LangGraph `create_react_agent` |
| 2 | Multi-agent orchestration | Done | JD Analyst, screening coordinator + parallel workers + Reviewer agent (sends unclear results back to a worker with a better search, one bounded round) + validator, Interview agent (MCP tools), outreach drafters with Jev as reviewer |
| 3 | Durable workflows, human in the loop | Done | Postgres checkpointer on both graphs; two approval `interrupt()` gates (shortlist, send); resume after failure; idempotent sends ledger |
| 4 | Production RAG | Done | Ingestion, PII masking, section-aware chunking, bge-small, Qdrant with tenant/status filter, Jev reranking (ranking v2), per-requirement citations in screening; recall@10 checked by the release gate |
| 5 | External tools with error handling and auth | Done | OpenRouter and Jev (timeouts, retries, backup models, clear 402 handling); our MCP server with server-side approval checks; Langfuse; API sign-in with roles, policy engine and audit log; SMTP email after approval (dry run by default; redirect and allowlist rails) |
| 6 | Production engineering | Done | Neon Postgres, retries, logging, Langfuse tracing (redacted), `llm_usage` token and cost ledger, `audit_events`, live progress timeline (graph streaming), `talentforge.evaluate` release gate with agent evaluation (screening accuracy on labelled candidates, agent-path checks, Jev as judge of interview plans), CI, Docker and a Render blueprint |

Deliverables: working app (done, local), README with architecture diagrams (done, `README.md`),
2-5 minute demo video (to do), single commit to the private repo (to do). The frontend is optional;
it is built (6 steps). Deployment: Dockerfile + `render.yaml` are ready; not deployed yet.

## Next steps, in order (notebook first, then `src/`, then the UI)

1. **JD Analyst agent:** done. `src/talentforge/agents/jd_analyst.py`: `gemini-2.5-flash-lite` with
   structured output, free backup `nvidia/nemotron-3.5-super-vl:free`. About $0.0003-0.0009 per JD.
2. **Jobs in Postgres + UI:** done. `src/talentforge/jobs.py`, `api/job_routes.py`
   (`GET/POST /api/jobs`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/search`,
   `POST /api/jobs/{id}/save`). Searching saves nothing (user's rule): it uses the scorecard on
   screen, even unsaved, and keeps the result in memory (`api/search_cache.py`, 1 hour, lost on
   restart). Save stores the scorecard, plus that search's candidates if the scorecard has not
   changed since the search (409 otherwise). Every search's cost is still written to llm_usage.
   The UI warns before leaving a job with unsaved changes. Each JD Analyst run and each search writes an `llm_usage` row; the
   UI shows the job's total cost. UI: job list, paste a JD, edit the scorecard (title, seniority, min
   years, requirements with weight, must-have and search phrase), find candidates, ranked cards with
   names from Postgres and the passages Jev judged.
2b. **Ranking v2:** done (`retrieval/ranking.py`, `retrieval/experience.py`, migration `0002`).
   Fixes the "1-3 year JD ranked a 6-year developer first" problem. Dense search with the scorecard
   query -> top 20 -> whole masked resume from Qdrant -> one Jev call per candidate (a yes/no per
   must-have + 0-4 skill fit) -> years worked out in code (summary statement, else job dates) ->
   score = 0.35 must-have coverage + 0.25 fit + 0.25 experience match + 0.15 dense position.
   Experience penalty is strict (user's choice): -0.25 per year above the range, -0.34 per year
   below. Below 0.5 the result says "no strong match". A scorecard with fewer than 2 requirements or
   no must-have is refused with a message (clarify instead of guessing). The JD Analyst now writes one
   skill per requirement (up to 10); comma lists are also split in code. Notebook section 13: right
   level in the top 3 went from 0.667 to 0.883 on 10 JDs, nDCG@10 0.909 -> 0.954. About $0.001 per
   search.
3. **Screening graph (LangGraph):** done. `src/talentforge/screening/graph.py`, `service.py`,
   `api/screening_routes.py`, migration `0003` (`screening_runs`), UI `frontend/src/Screening.tsx`.
   coordinator -> `Send` one screen_worker per shortlisted candidate (parallel, RetryPolicy 3) ->
   validate (every candidate screened, every cited chunk belongs to them) -> rank -> approval
   `interrupt()`. Per requirement: Qdrant search of that candidate only (server-side filter) -> best 2
   passages -> one Jev call (`sufficient` yes/no + 0-4 `score`) -> route in code: no passage or
   sufficient < 0.5 = "not enough evidence", confidence < 0.6 = "needs review", else scored.
   Final = 0.75 x weighted requirement score + 0.25 x experience match. State is saved by the
   Postgres checkpointer; a run that stops early can be resumed. Decision -> job_candidates stage
   `shortlisted` / `rejected`. Only the job's saved candidates can be screened; screening uses the
   saved scorecard. Notebook section 14: 5 candidates in 7.7 s, 50 Jev calls, $0.0014; survived a
   simulated restart while paused. API: `POST /api/jobs/{id}/screenings`,
   `GET /api/jobs/{id}/screenings`, `GET /api/screenings/{id}`, `POST /api/screenings/{id}/decision`,
   `POST /api/screenings/{id}/resume`.
3b. **Interview agent:** done. `agents/interviewer.py`, `interviews.py`, `api/interview_routes.py`,
   `mcp_server.py`, UI `frontend/src/Interview.tsx`, migration `0004` (`interview_plans`).
   LangGraph `create_react_agent` with tools from our MCP server (`talentforge.mcp_server`, FastMCP,
   stdio, read-only: `get_screening`, `search_resume`; refuses anything not approved; masked text
   only), loaded with `langchain-mcp-adapters`. Model `upstage/solar-mini-4-5`, backup
   `deepseek/deepseek-v4-flash-0731` (config `interview_model`); notebook section 15 compared 4
   models. Guardrails: 20-step limit, 8 tool calls (get_screening 1, search_resume 7), repeats
   blocked, IDs pinned, topic 120 chars / 3 passages, tool output 4,000 chars, 90 s per run, 45 s /
   1 retry / 3,000 output tokens per model call, 12 model calls and 40,000 input tokens per run;
   output checks for citations, requirement names, 4-8 questions, duplicates and protected
   attributes (dropped questions are kept with the reason); one bounded fix-up call if a missing
   must-have has no question; next model tried on failure. The MCP server runs as a subprocess
   from the API, on a fresh Proactor loop on Windows. API: `POST/GET /api/screenings/{id}/interviews`,
   `PUT /api/interviews/{id}`. UI: "Plan interview" on approved candidates, editable questions,
   "how the agent worked" trace. One plan: about 26 s, 6 tool calls, $0.0003.
3c. **JD Analyst hardening:** done. Notebook section 16 compared Gemini 2.5 Flash Lite with Solar
   on 11 JDs: same search quality, but Solar over-marked must-haves (HR 9/9, UX 7/7), mislabelled
   seniority and returned "0-0 years" on the injection JD, so **Gemini stays**. Both models obeyed
   the injected "everything must-have, weight 5". Fixes: sentences addressed to the AI are removed
   in code before the model reads the JD; Jev asks whether the original text tries to instruct an
   AI (logged as `jd_injection_check`); a maximum of 0 years is read as not stated; a scorecard with
   every requirement must-have at weight 5 gets a warning. Warnings are stored in `jobs.warnings`
   and shown on the job page. Test: the injection JD now gives 3 must-haves of 6 with mixed weights,
   the removed text is shown, and Jev rates it 99% likely an injection.
3d. **Screening passage choice:** done. Inside one resume, similarity alone barely separates passages
   (0.48-0.57), so the strong "Containerized applications using Docker" passage ranked 3rd and was
   cut. Now passages that name the requirement come first (experience before the skills list), then
   similarity, top 3 (`pick_passages`). Notebook section 17, 20 candidates against the specs: skills
   found 0.880 -> 0.976 (12 newly found, none lost); skills not in the resume scored anyway 14% ->
   17%, mostly implied skills. Existing runs keep their old results; screen again to see the change.
3e. **No-credit handling:** done. A 402 from OpenRouter raises `ModelCreditsExhausted`
   (`errors.py`); every route shows "The model account has run out of credits..." instead of a
   generic error; the screening worker does not retry it, so the run stops at once with its state
   saved and can be resumed; the Interview agent does not try the backup model (same account); the
   JD Analyst still runs if only the injection check fails, with a warning.
4. **UI part 2:** done. Job page, discovery shortlist, screening board with evidence per
   requirement, approve or edit the shortlist.
5. **GitHub tool** (read-only, token, timeouts, retries): not built; dropped for time.
6. **Interview agent and outreach graph:** done. Invite draft, checks in code, Jev review, Gate 2
   `interrupt()`, send gateway with idempotency key, `.ics`. SMTP sender behind `EMAIL_MODE=smtp`
   (dry run by default).
7. **MCP:** done (the Interview agent's tools come from our MCP server).
8. **Observability and evaluation:** done. Langfuse traces, token and cost ledger,
   `talentforge.evaluate` release gate; security hardening (sign-in, roles, policy, audit log).
9. **Deliverables:** README and architecture diagrams done; still to do: single commit, push,
   demo video.

If time runs short, do 1-4 first (a full discovery -> screening -> approval demo), then 6, 5, 7, 8.

## Code layout

```
talentforge/
  data/synthetic/        specs.json, text/, pdf/   (fictional people)
  docs/PROJECT_PLAN.md   this file
  migrations/            Alembic (alembic.ini at the repo root)
  frontend/              React + Vite UI (proxies /api to :8000)
  notebooks/workbench.ipynb   experiments; every step is tried here first
  src/talentforge/
    config.py            settings from .env (secrets as SecretStr)
    tls.py               OS certificate store (corporate TLS inspection)
    synthetic.py         spec -> LLM resume -> PDF
    ingestion/           cleaning, PII masking, sections, chunking, PDF loader
    indexing/            bge-small embeddings, Qdrant store
    retrieval/           Jev client, discovery (dense -> Jev blend)
    db/                  SQLAlchemy models, sessions, LangGraph checkpointer, seed
    api/                 FastAPI routes and schemas
    main.py              the FastAPI app
    ingest.py            CLI: index PDFs into Qdrant
    discover.py          CLI: search from the terminal
    security.py          injection check, redaction (traces, audit), Qdrant tenant/status filter
    policy.py            policy engine: roles, unknown actions denied, rate limits, cost cap
    api/auth.py          password sign-in, signed sessions, fixed API tokens, throttling
    api/audit.py         authorize("action") on every route, sign-in audit, audit summary
    evaluate.py          release gate (evaluation/: guardrails, security, policy, retrieval)
```

## Security controls (against the agentic-systems reference, part VII)
- **Sign-in:** people use a username and password; `API_USERS` stores salted scrypt hashes and a
  role. The API issues signed, expiring sessions; password or role changes revoke old sessions.
  `API_TOKEN` remains an admin token for scripts. With no users or token, protected requests fail
  closed. Wrong passwords and tokens are throttled per account/address
  (`TRUST_FORWARDED_FOR=true` only behind your own proxy). Security headers, 1 MB body limit.
- **Roles:** viewer reads jobs and results; recruiter can create jobs, run and approve screening,
  plan interviews and approve outreach; admin also reads the Audit page. The API enforces the
  permissions independently of the UI.
- **Policy engine** (`policy.py`): each route declares an action; `decide` returns allow or deny in
  code. Unknown actions are denied. Paid actions are limited per user per hour
  (`ACTION_LIMITS_PER_HOUR`) and stop once a job's model spend reaches `JOB_COST_CAP_USD`
  (default $1). Approvals (`screening.decide`, `outreach.decide`) need recruiter or admin; the
  graphs pause with `interrupt()` until then, and sends go through the idempotent sends ledger.
- **Audit log:** one `audit_events` row per decision (user, role, action, outcome, reason, job,
  redacted body summary). If the row cannot be written, the action is refused.
  `GET /api/audit/summary` (admin) shows denial rate and approval rejection rate.
- **Untrusted text:** JD instruction sentences are stripped; resume chunks that talk to an AI are
  flagged at ingest and replaced by a marker before Jev (search, ranking, screening) or the
  interview agent (MCP) reads them.
- **Least privilege:** the MCP server is read-only and serves only approved runs; the interview
  agent's tools are wrapped with budgets and pinned IDs.
- **Data scope:** every chunk carries `tenant_id` and `status`; `QDRANT_SCOPE_FILTER=true` applies
  them to every resume search.
- **PII:** emails, URLs, phones, PAN, Aadhaar, dates of birth and names are masked before indexing;
  traces in Langfuse are redacted the same way, and name/email fields are hidden by key.
- **Checks:** `uv run python -m talentforge.evaluate --offline` (free) runs the guardrail, security
  and policy checks; without `--offline` it also scans the index for PII, instructions and scope.

## Known gaps
- Live progress events are kept in memory per API process (fine for one worker).
- No parent pipeline graph: the recruiter starts each stage (by choice), and the stages hand over
  through Postgres. Inside screening, the Reviewer agent loops work back to the workers.
- Rate limits and wrong-token throttling are kept in memory: they reset on restart and are per
  process. Use a shared store (Redis) before running more than one API worker.
- Injection detection is a regex; it catches the common phrasings, not paraphrases. The other
  layers (no write tools for agents, approvals, checks on output) are what limit the damage.
- Name masking only looks at the first lines of a resume. Names further down (references, for
  example) are not caught.
- The synthetic resumes all follow one format, so the chunker has not been tested on varied layouts.
- `langchain-community` (PyMuPDFLoader, FastEmbedEmbeddings) prints a warning that it is being sunset.
- The cost shown in the UI is per search. There is no running total yet.
- `pyproject.toml` still lists packages nothing uses yet (langfuse, python-multipart). They will be
  needed later.
