# TalentForge: project plan and status

Hackathon: AgentForge 2026, Theme 1 (AI-Powered Talent and Workforce Platforms).
Deadline: 4 December 2026, 11:59 PM IST. Individual project. Keep the repo private until it ends.

## What it is
An autonomous hiring co-pilot. A recruiter gives it a job description and a batch of resumes. It scores
every candidate against a scorecard with cited evidence, ranks them, writes tailored interview kits and
drafts invites. It pauses for recruiter approval at two gates: the shortlist, and the outreach.

## Mandatory requirements and where they are met
1. LangGraph is the core orchestrator (Tasks 11, 12, 14).
2. Multi-agent: JD Analyst, Screening agents (parallel, one per candidate), Interview agent,
   Scheduler/Comms agent, plus a validator and ranker.
3. Durable workflows and human-in-the-loop: Postgres checkpointer, two `interrupt()` gates, idempotent sends.
4. Production RAG: hybrid dense + sparse retrieval, RRF fusion, cross-encoder rerank, citations on every score.
5. External tools: GitHub (read-only), SMTP email, `.ics` calendar invites. All with timeouts and retries.
6. Production engineering: Postgres + Qdrant, retries and fallbacks, Langfuse tracing, evaluation, token and cost tracking.

## Design decisions
- The graph owns the flow. LLMs act inside bounded nodes. Authorization, citation existence, idempotency
  and final decisions stay in plain code.
- Two AI layers:
  - Generative (OpenRouter chat models, tiered with a fallback): JD to scorecard, rationales, interview
    questions, emails.
  - Decision (Jev, `typesafe/jev-1.14` via `langchain-typesafe`): triage and injection check, track and
    seniority, per-requirement Score, evidence sufficiency, draft review. Confidence routes uncertain cases
    to the human. Needs a chat-model fallback when Jev is unavailable.
  - Reason for Jev: the Jack & Jill case study cut screening cost 88% ($0.755 to $0.092 per 1,000) and
    halved latency, with recall and AUC unchanged.
- Qdrant stores only text searched by meaning: PII-masked resume chunks (dense + sparse vectors, metadata
  `candidate_id`, `chunk_id`, `parent_id`, `section_type`, `source_version`, `tenant_id`, `status`), and
  optionally a small company hiring-knowledge collection.
- Postgres stores everything structured: jobs, scorecards, candidate identity (unmasked), assessments
  (score, confidence, cited `chunk_id`), shortlist, approvals, kits, emails, idempotency ledger, and
  LangGraph checkpoints.
- Mask PII before any call to Jev or an LLM. Keep originals out of logs and traces.
- Retrieval is filtered server-side by candidate, tenant and version. Resume text is untrusted input.
- Retrieval is built in measured steps: dense baseline, then hybrid + RRF, then rerank. Keep a stage only
  if the eval set shows it helps.
- Per-decision failure rules for Jev: injection check fails closed for risky actions; routing falls back to
  searching everything; chunk screening keeps chunks but marks them untrusted; evidence and review checks
  fall back to deterministic checks.
- Out of core scope: interview answer-grading, Graph RAG, Google Calendar OAuth.

## Stack
Python 3.12 with uv. FastAPI. SQLAlchemy 2 + Alembic + psycopg 3. LangGraph + LangChain.
OpenRouter for LLMs. Jev via `langchain-typesafe`. FastEmbed for local embeddings and reranking
(`bge-small` dense, Qdrant BM25 sparse, `bge-reranker-base`). Qdrant. Postgres on Neon (Singapore).
Langfuse. PyMuPDF. React (Vite) frontend. Deploy: Vercel (frontend), Render or Railway (backend),
Qdrant Cloud, Neon, Langfuse Cloud.

## Tasks
1. [x] Scaffolding with uv, config, `/health`, lint and type checks.
2. [x] Domain models, Postgres persistence, jobs and candidates API, Alembic (live on Neon).
3. [x] Resume ingestion: PDF extraction, section-aware chunking with parent-child links, stable IDs, PII masker.
4. [ ] FastEmbed embeddings and Qdrant indexing, idempotent upsert.
5. [ ] Retrieval v1: dense + server-side access filter, returns citations.
6. [ ] OpenRouter model layer: tiers, timeouts, retries, fallback, token and cost capture.
7. [ ] Single-candidate screening vertical slice, with abstention when evidence is missing.
8. [ ] Jev decision layer with PII masking, thresholds, logging and chat-model fallback.
9. [ ] Retrieval v2: sparse + RRF + rerank, labeled eval set, Recall@K / MRR / nDCG.
10. [ ] JD Analyst agent (JD to weighted scorecard).
11. [ ] LangGraph pipeline: coordinator, `Send` fan-out, validator, rank, Postgres checkpointer.
12. [ ] Human gate 1: approve or edit the shortlist.
13. [ ] Interview agent.
14. [ ] Scheduler/Comms agent, tool gateway with policy checks, idempotency ledger, gate 2, `.ics`.
15. [ ] GitHub tool for technical candidates.
16. [ ] Langfuse observability with cost per candidate.
17. [ ] Evaluation and release gate (trajectory checks; chat-model scorer vs Jev on a labeled set).
18. [ ] React frontend: pipeline board, two approval queues, cost view.
19. [ ] Deploy, README, architecture diagram, seed data (include an injection resume), demo script.

## Current state (end of Task 3)
- API: `GET /health`; `POST/GET /jobs`; `GET /jobs/{id}`; `POST/GET /jobs/{id}/candidates`.
- Tables `jobs` and `candidates` exist in Neon. Migration `0f8859f47c58`.
- Ingestion library in `talentforge/ingestion/` (`pdf.py`, `pii.py`, `chunking.py`). Not yet wired to an endpoint or Qdrant.
- 22 tests pass, using in-memory SQLite. ruff (src, tests) and mypy are clean.
- If `uv run pytest` or `mypy` fails with a trampoline error, use `uv run python -m pytest` or `python -m mypy`.
- `CandidateRead` never returns `resume_text`.

## Working notes
- Run: `uv sync`, `uv run pytest -q`, `uv run uvicorn talentforge.main:app --reload`.
- Migrations: `uv run alembic revision --autogenerate -m "msg"`, then `uv run alembic upgrade head`.
- Secrets live only in `.env` (git-ignored). Copy `.env.example`. Never paste keys into chat.
- Docker is not installed. Qdrant runs in embedded local mode (`.qdrant_data/`) until deploy.
- Keep the project out of OneDrive. It locks `.venv` and breaks `uv add`.
- Still needed from the user: `OPENROUTER_API_KEY` (from Task 6), Langfuse keys (Task 16), GitHub token (Task 15).
