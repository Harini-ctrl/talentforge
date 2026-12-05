# TalentForge: an evidence-driven, multi-agent hiring co-pilot

**Live app: https://talentforge-o1ca.onrender.com** ·
**[Demo video](https://drive.google.com/file/d/1zUoNJRKZ2g2ESqCTZVy-EHZx1QHwzWE6/view?usp=sharing)** ·
[demo accounts](#try-it-demo-accounts) · built for AgentForge 2026, Theme 1 (AI-powered talent and
workforce platforms)

A hiring co-pilot built on **LangGraph**. A recruiter pastes a job description and TalentForge takes it
from there. Agents turn the description into a scorecard and find matching people in a resume index.
They screen each shortlisted person against every requirement, with cited proof, and plan the
interviews. Finally they draft the invites. Nothing important happens without a person: the run
**pauses for the recruiter's approval** twice, before a shortlist is accepted and before any email
is sent. A Postgres checkpointer saves the state after every step, so a paused or interrupted run
resumes from its last saved step.

## Key results

Measured on a golden set of 112 fictional people with known answers ([details](#golden-set));
these are benchmark results, not evidence of real-world hiring performance.

| What improved | Before | After | What changed |
|---|---|---|---|
| Right experience level in the top 3 | 0.667 | **0.883** | Ranking v2: years worked out in code, one Jev check per must-have (notebook experiment, 10 job descriptions) |
| Ranked search nDCG@10 | 0.909 | **0.954** | same |
| Skills a candidate has, found by screening | 0.880 | **0.976** | Passages that name the requirement are judged first |

On the hand-labelled AI Engineer job, where 12 similar profiles compete with 100 others, search
reaches **nDCG@10 0.969**, finds **8 of 8** relevant people in the top 10, and puts exactly the
**3** right people in the top 3. The release gate passes **63 / 63** checks, and one complete hiring run, from the job description
to sent invites, cost **$0.0028** ([breakdown](#cost-of-one-complete-hiring-run)).

## How TalentForge meets the six requirements

| Requirement | How TalentForge meets it | Where |
|---|---|---|
| 1. LangGraph | Two LangGraph graphs (screening and outreach) built from `Send` fan-out, `interrupt()` and a Postgres checkpointer; the Interview agent is a LangGraph `create_react_agent` | [LangGraph workflows](#langgraph-workflows), `screening/graph.py`, `outreach/graph.py`, `agents/interviewer.py` |
| 2. Multi-agent orchestration | JD Analyst, parallel screening workers, a Reviewer agent that sends unclear results back to a worker, the Interview agent with tools, and parallel invite drafters; a coordinator delegates the work and the agents hand results to each other through the graphs and Postgres | [Architecture](#architecture), `agents/`, `screening/`, `outreach/` |
| 3. Durable workflows and human-in-the-loop | Every step checkpointed in Postgres; two `interrupt()` approvals (shortlist, invites); a failed run resumes from its last saved step; sends are idempotent | [LangGraph workflows](#langgraph-workflows), `db/checkpoints.py`, `outreach/gateway.py` |
| 4. Production-grade RAG | PDF ingestion, PII masking, section-aware chunking, bge-small embeddings, Qdrant with tenant and status filters, Jev reranking, cited proof per requirement; each stage chosen by comparison against a golden set | [RAG pipeline](#rag-pipeline), [How we chose the pipeline](#how-we-chose-the-pipeline-dense-search--jev), `ingestion/`, `indexing/`, `retrieval/` |
| 5. External tools and integrations | Our own MCP server (two tools, approval checked on the server, call budgets); OpenRouter models, the Jev decisions API, Qdrant Cloud, Neon, Langfuse and SMTP, each with timeouts, retries, backup models or fail-closed checks; sign-in, roles and a policy engine for authorization | [MCP server](#mcp-server-the-interview-agents-tools), [Security](#security), `mcp_server.py`, `api/` |
| 6. Production engineering | Postgres with Alembic migrations; retries, backup models and resume; Langfuse tracing and logs; a release gate with 12 metrics and 63 checks on a golden set; a token and cost ledger for every model call | [Reliability](#reliability-and-production-engineering), [Measured results](#measured-results), `evaluation/`, `observability.py` |

## Contents

- [The six requirements](#how-talentforge-meets-the-six-requirements) · [Try it: demo accounts](#try-it-demo-accounts)
- [The problem](#the-problem) · [Features](#features) · [Screenshots](#application-screenshots)
- [Architecture](#architecture): [LangGraph workflows](#langgraph-workflows),
  [MCP server](#mcp-server-the-interview-agents-tools), [RAG pipeline](#rag-pipeline)
- [How we chose the pipeline](#how-we-chose-the-pipeline-dense-search--jev) · [Other key decisions](#other-key-decisions-and-why) · [Golden set](#golden-set) · [Measured results](#measured-results)
- [Reliability](#reliability-and-production-engineering) · [Security](#security) ·
  [Technology choices](#technology-choices)
- [Project structure](#project-structure) · [Run locally](#run-locally) ·
  [Docker and deployment](#docker-and-deployment) · [Limitations](#limitations)

Experiments behind every choice: [notebooks/workbench.ipynb](notebooks/workbench.ipynb).
Decisions, evidence and status: [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md).

## Try it: demo accounts

**Hosted app: https://talentforge-o1ca.onrender.com.** It runs on a free plan, so the first visit
after a quiet spell takes about a minute while it wakes up.

These accounts are **temporary, for judging only**. They use a separate, low-credit model account,
and the passwords are rotated after judging.

| Role | Username | Password | What it can do |
|---|---|---|---|
| Admin | `admin` | `dChYwzS85XCtSx3i` | Everything a recruiter can, plus the **Audit log** page |
| Recruiter | `asha` | `ux7CcMXy4cj7jKr4` | Create jobs, search, screen, approve shortlists, plan interviews, approve outreach |
| Viewer | `ravi` | `nHCsdZqBtPnxWipm` | Read jobs and results only; every change is refused by the API |

**Quick test (about 5 minutes):**

1. Sign in as `asha`. Open the **AI Engineer** job (already screened) or create one with
   **+ New job**.
2. **Candidates:** click **Find candidates** and open a result's matching passages.
3. **Screening:** open a requirement's **Proof** to see the cited resume passages.
4. **Interviews:** click **Plan interview** (about 30 seconds); the agent calls the MCP tools.
5. **Outreach:** write an invite, edit it, approve it, then read it in the test inbox below.
6. Sign in as `ravi` and click **Create job**: the API refuses it. Sign in as `admin` to see the
   refusal in the **Audit log**.

**Real email.** Approved invites are sent by SMTP with an `.ics` calendar invite attached: on the
hosted app through Brevo's relay on port 2525 (Render's free plan blocks the usual email ports),
locally through Gmail. Every invite is redirected to one test inbox: open [yopmail.com](https://yopmail.com) and enter
`talentforge-demo`. **The inbox is public**, so anyone can read it; it only ever receives invites
about fictional candidates.

## The problem

Screening is the slowest and least consistent part of hiring. A recruiter reads hundreds of resumes
against a vague JD, keyword filters miss people who describe the same skill differently, and AI
tools that "score" candidates rarely show *why*. TalentForge addresses each of these:

- **Structured requirements.** The JD becomes an editable scorecard of requirements with weights
  and must-haves.
- **Proof for every score.** Each requirement is judged from cited resume passages. When the proof
  is missing or the model is unsure, the requirement says so ("not enough evidence", "needs review")
  instead of guessing.
- **People decide.** The recruiter approves the shortlist and every invite. Agents do the reading
  and the drafting.
- **Cost is visible.** One candidate search costs about $0.001 and screening five candidates about
  $0.0014. Every job shows its total model spend.

## Features

The UI follows the same six steps.

| Step | What happens | Agent / component |
|---|---|---|
| 1. Job | Paste a JD. Sentences that look like instructions to an AI are removed in code, and Jev flags likely injection. | **JD Analyst** (Gemini 2.5 Flash Lite, structured output) |
| 2. Scorecard | Edit the role, seniority, years and requirements (weight, must-have, search phrase). | Recruiter |
| 3. Candidates | Dense search in Qdrant, then a Jev check per candidate: must-haves, skill fit, and years worked out in code. Results are ranked with the passages used. | RAG pipeline + **Jev** reranker |
| 4. Screening | One worker per candidate runs in parallel, with per-requirement evidence and citations. A **Reviewer agent** checks their work and sends unclear results back to a worker with a better search (once). Then validation and ranking. **Pause 1: the recruiter approves the shortlist.** | **Screening graph** (LangGraph) + **Reviewer agent** |
| 5. Interviews | A tool-calling agent reads the approved screening and searches the resume through **our MCP server**, then writes targeted questions with citations. | **Interview agent** (`create_react_agent` + MCP) |
| 6. Outreach | Interview slots are picked in code. A cost-efficient language model drafts each invite, code checks it, and Jev reviews it. **Pause 2: the recruiter edits and approves.** A dry run writes an `.eml` with an `invite.ics` attachment; `EMAIL_MODE=smtp` emails for real. | **Outreach graph** (LangGraph) |

## Application Screenshots

### 1. Job Description Analysis
![Job Analysis](screenshots/01_job_analysis.png)

### 2. Prompt-Injection Check
![Prompt-injection check](screenshots/02_editable_scorecard.png)

### 3. Candidate Search and Ranking
![Candidate Ranking](screenshots/03_candidate_ranking.png)

### 4. Multi-Agent Screening
![Screening Results](screenshots/04_screening_results.png)

### 5. Evidence-Based Evaluation
![Evidence Citations](screenshots/05_evidence_citations.png)

### 6. Human-in-the-Loop Approval
![Shortlist Approval](screenshots/06_shortlist_approval.png)

### 7. MCP-Powered Interview Agent
![Agent Progress](screenshots/07_interview_agent_progress.png)

### 8. Generated Interview Questions
![Interview Questions](screenshots/08_interview_questions.png)

### 9. Automated Outreach
![Outreach Results](screenshots/09_outreach_results.png)

### 10. Invites Sent
![Invites sent](screenshots/10_login.png)

### 11. Admin Audit Log
![Audit Log](screenshots/11_audit_log.png)

## Architecture

```mermaid
flowchart TB
    R(["Recruiter"]) --> UI["<b>React UI</b><br/>6 steps, live agent timeline"]
    UI -->|"HTTPS + bearer token"| API["<b>FastAPI</b><br/>sign-in, roles, policy engine, audit log"]
    API --> PIPE

    subgraph PIPE["Agent pipeline - LangGraph, checkpointed in Postgres"]
        direction LR
        A1["<b>JD Analyst</b><br/>JD to scorecard"] --> A2["<b>Search</b><br/>RAG + Jev rerank"]
        A2 --> A3["<b>Screening graph</b><br/>parallel workers<br/>+ Reviewer agent"]
        A3 --> G1{{"Human approval<br/>shortlist"}}
        G1 --> A4["<b>Interview agent</b><br/>tools via MCP"]
        A4 --> A5["<b>Outreach graph</b><br/>draft, check, review"]
        A5 --> G2{{"Human approval<br/>invites"}}
        G2 --> SEND["<b>Send gateway</b><br/>idempotency key + ledger"]
    end

    A4 <-->|"tool calls"| MCP["<b>Our MCP server</b><br/>get_screening, search_resume<br/>approval checked on the server"]
    MCP --> DATA
    PIPE --> DATA
    PIPE --> EXT
    SEND --> EM

    subgraph DATA["Data"]
        direction LR
        PG[("<b>Postgres</b> (Neon)<br/>jobs, runs, checkpoints<br/>cost ledger, audit log")]
        QD[("<b>Qdrant</b><br/>PII-masked resume chunks")]
    end

    subgraph EXT["External services"]
        direction LR
        OR["<b>OpenRouter</b><br/>LLMs"] ~~~ JV["<b>Jev</b><br/>judging API"] ~~~ LF["<b>Langfuse</b><br/>tracing"] ~~~ EM["<b>Email</b><br/>SMTP or dry run"]
    end

    PG ~~~ QD

    classDef user fill:#4f46e5,stroke:#4f46e5,color:#ffffff
    classDef app fill:#f5f3ff,stroke:#7c3aed,color:#2e1065
    classDef agent fill:#ffffff,stroke:#6366f1,color:#111827
    classDef gate fill:#fff4e0,stroke:#d97706,color:#7c2d12
    classDef data fill:#ecfdf5,stroke:#059669,color:#064e3b
    classDef ext fill:#ffffff,stroke:#94a3b8,color:#0f172a
    classDef code fill:#ecfdf5,stroke:#059669,color:#064e3b
    classDef tool fill:#f5f3ff,stroke:#7c3aed,color:#2e1065
    class R user
    class UI,API app
    class A1,A2,A3,A4,A5 agent
    class G1,G2 gate
    class PG,QD data
    class OR,JV,LF,EM ext
    class SEND code
    class MCP tool
    style PIPE fill:#f8f8ff,stroke:#c7d2fe
    style DATA fill:#f6fef9,stroke:#a7f3d0
    style EXT fill:#f8fafc,stroke:#cbd5e1
```

**How to read it:** the recruiter works in the UI. Every request is signed in and checked by the
policy engine, then handed to the agents. The agents work left to right and **stop twice for a
human decision** (orange). Only after the second approval does the send gateway email anyone.
State is checkpointed in Postgres after each step, so a paused or interrupted run resumes from
its last saved step. The Interview agent reaches resume data only through **our own MCP server**
(purple), which checks the approval on every call. The agents read only PII-masked resumes from
Qdrant, and reach the outside world (models, Jev, tracing, email) only through the services at the
bottom.

| Part | What it is |
|---|---|
| AI agents | JD Analyst, screening workers, Reviewer, Interview agent, invite drafter: each makes a model call, and its output is checked in code |
| Plain code | Search scoring, years of experience, validation, ranking, interview times, the send gateway |
| Human gates | Approve the shortlist; approve the invites (`interrupt()`, paused until a person decides) |

### LangGraph workflows

**Screening graph:** proof for every requirement, checked twice, then a human decides.

```mermaid
flowchart LR
    S(["Start"]) --> C["<b>Coordinator</b><br/>one task per candidate"]
    C -->|"parallel"| W["<b>Screen workers</b><br/>search the resume,<br/>Jev judges each requirement"]
    W --> RV{"<b>Reviewer agent</b><br/>any unclear results?"}
    RV -->|"yes, once"| RW["<b>Recheck worker</b><br/>new search phrase"]
    RW --> RV
    RV -->|"no"| V["<b>Validator</b><br/>every citation belongs<br/>to the candidate"]
    V --> RK["<b>Rank</b><br/>score in code"]
    RK --> H{{"Recruiter approves<br/>the shortlist"}}
    H --> E(["Shortlist saved"])

    classDef io fill:#4f46e5,stroke:#4f46e5,color:#ffffff
    classDef step fill:#ffffff,stroke:#6366f1,color:#111827
    classDef agent fill:#f5f3ff,stroke:#7c3aed,color:#2e1065
    classDef gate fill:#fff4e0,stroke:#d97706,color:#7c2d12
    classDef check fill:#ecfdf5,stroke:#059669,color:#064e3b
    classDef store fill:#ecfdf5,stroke:#059669,color:#064e3b
    class S,E io
    class C,RK step
    class W,RW,RV agent
    class V check
    class H gate
```

**Outreach graph:** invites are drafted and checked, and nothing is sent until the recruiter approves.

```mermaid
flowchart LR
    S(["Start"]) --> P["<b>Prepare</b><br/>interview times<br/>picked in code"]
    P -->|"parallel"| D["<b>Draft workers</b><br/>model writes, code checks,<br/>Jev reviews tone"]
    D --> CO["<b>Collect</b><br/>one board of drafts"]
    CO --> H{{"Recruiter edits<br/>and approves"}}
    H --> SE["<b>Send</b><br/>edits re-checked,<br/>idempotency key + ledger"]
    SE --> E(["Invites sent<br/>email or .eml"])

    classDef io fill:#4f46e5,stroke:#4f46e5,color:#ffffff
    classDef step fill:#ffffff,stroke:#6366f1,color:#111827
    classDef agent fill:#f5f3ff,stroke:#7c3aed,color:#2e1065
    classDef gate fill:#fff4e0,stroke:#d97706,color:#7c2d12
    classDef check fill:#ecfdf5,stroke:#059669,color:#064e3b
    classDef store fill:#ecfdf5,stroke:#059669,color:#064e3b
    class S,E io
    class P,CO step
    class D agent
    class SE check
    class H gate
```

Legend: purple = AI agents, white = plain code, green = checks and safe actions,
orange = paused for a person (`interrupt()`).

**Multi-agent verification through a bounded reviewer feedback loop.**
- **How it works.** After the workers finish, the Reviewer agent looks at the results. It picks the
  unclear or unproven requirements (must-haves first, at most 3 per candidate and 15 per run). For
  each one it writes a better search, such as "Kubernetes → deploying and managing applications on
  Kubernetes clusters", plus other names for the skill. A worker then searches and judges the
  requirement again, and the graph keeps the better of the two results.
- **Bounded.** The loop runs at most once.
- **Safe.** The reviewer never sees resume text, only the requirement and the worker's reason;
  restricting its input this way reduces its exposure to prompt injection. If its model fails, a rule in code writes the search.
- **Checked.** The release gate runs the loop and confirms that only unclear requirements are sent
  back, at most once, that the better result is kept, and that the run still pauses for approval.

Both graphs save state with `langgraph-checkpoint-postgres`. A run paused at `interrupt()` survives
a server restart and is resumed on the same thread with the recruiter's decision. A run that failed
midway (for example, the model ran out of credits) can be resumed from its last saved step.
Workers use a `RetryPolicy`, but never retry a credits error.

### MCP server: the Interview agent's tools

`src/talentforge/mcp_server.py` is our own MCP server (FastMCP). Locally the agent starts it
as its own process over stdio. On the free hosted plan (512 MB) the same server runs inside
the app over MCP's in-memory transport (`MCP_TRANSPORT`). This keeps the app within the 512 MB
limit: a separate MCP server process needs about 320 MB of its own (measured), and the app itself
about 380 MB. The Interview agent
(`create_react_agent`) loads its tools through `langchain-mcp-adapters` and chooses which topics to
look up.

| Tool | What it returns |
|---|---|
| `get_screening(run_id, candidate_id)` | The approved screening result: each requirement's status, 0-4 score, reason and cited passage IDs, plus experience against the range |
| `search_resume(run_id, candidate_id, topic, limit)` | The best PII-masked passages of that candidate's resume for a topic, with chunk IDs |

- **Authorization on the server, not in the prompt.** Every call checks that the screening run is
  approved and that the candidate was approved in it; anything else is refused (fail closed). The
  tools are read-only, return only masked text, and withhold a passage that looks like an
  instruction to an AI.
- **Budgets in the agent.** At most 8 tool calls per plan (`get_screening` once, `search_resume`
  up to 7), repeated calls refused, run and candidate IDs pinned, 3 passages per search, 20 graph
  steps, 12 model calls, 40,000 input tokens and 90 seconds per run. A refused or failed call is
  reported to the model, which then writes the plan.
- **Checked output.** 4 to 8 questions; citations must be chunk IDs a tool returned; questions on
  protected attributes are dropped; a missing must-have without a question gets one bounded fix-up
  call with no tools.

### RAG pipeline

```mermaid
flowchart LR
    subgraph IN["Indexing - once per resume"]
        direction LR
        PDF(["Resume PDF"]) --> L["<b>Load + clean</b><br/>PyMuPDF, ftfy"]
        L --> M["<b>Mask PII</b><br/>name, email, phone,<br/>PAN, Aadhaar, DOB"]
        M --> CH["<b>Chunk by section</b><br/>experience, skills, ..."]
        CH --> F["<b>Flag + tag</b><br/>injection check,<br/>tenant + status"]
        F --> EM["<b>Embed</b><br/>bge-small"]
    end

    EM --> Q[("<b>Qdrant</b><br/>masked chunks")]

    subgraph OUT["Search - every query"]
        direction LR
        DS["<b>Dense search</b><br/>tenant filter,<br/>top 200 chunks"] --> RR["<b>Jev rerank</b><br/>must-haves + fit<br/>for the top 20"]
        RR --> SC["<b>Score in code</b><br/>+ years of experience"]
        SC --> RES(["Ranked candidates<br/>with cited passages"])
    end

    Q --> DS

    classDef io fill:#4f46e5,stroke:#4f46e5,color:#ffffff
    classDef step fill:#ffffff,stroke:#6366f1,color:#111827
    classDef agent fill:#f5f3ff,stroke:#7c3aed,color:#2e1065
    classDef gate fill:#fff4e0,stroke:#d97706,color:#7c2d12
    classDef check fill:#ecfdf5,stroke:#059669,color:#064e3b
    classDef store fill:#ecfdf5,stroke:#059669,color:#064e3b
    class PDF,RES io
    class L,CH,EM,DS,SC step
    class M,F check
    class RR agent
    class Q store
    style IN fill:#f8f8ff,stroke:#c7d2fe
    style OUT fill:#f8f8ff,stroke:#c7d2fe
```

### How we chose the pipeline: dense search + Jev

Every stage of the pipeline was chosen by comparing the alternatives in
[notebooks/workbench.ipynb](notebooks/workbench.ipynb) (sections 8 to 10), each search running as a
LangChain retriever over the same Qdrant index and scored against the golden set. We tried four
first-stage designs and two second-stage rerankers before settling on **dense search, then a Jev
blend on the top 20 candidates**.

**30 role queries** (notebook section 8): every design is near-perfect, because each role uses its
own vocabulary, so these queries cannot tell the designs apart.

| Design | p@5 | recall@10 | nDCG@10 | ms per query |
|---|---|---|---|---|
| dense (bge-small) | 0.947 | 0.980 | 0.981 | 16 |
| sparse (BM25) | 0.947 | 1.000 | 0.995 | 4 |
| dense + sparse (hybrid, RRF) | 0.967 | 1.000 | 0.996 | 16 |
| dense + cross-encoder rerank | 0.980 | 1.000 | 0.999 | 1,755 |
| dense + sparse + cross-encoder rerank | 0.973 | 1.000 | 0.998 | 1,256 |

**28 harder queries** (notebook sections 9 and 10), built to separate them: skills shared across
roles (Python, Docker), a role at a seniority level, the job described in plain language with no
skill keywords, and neighbouring roles ("not a machine learning role"):

| Design | p@5 | recall@10 | nDCG@10 |
|---|---|---|---|
| dense | 0.893 | 0.968 | 0.950 |
| sparse (BM25) | 0.771 | 0.904 | 0.874 |
| dense + sparse (hybrid, RRF) | 0.900 | 0.979 | 0.948 |
| dense + cross-encoder rerank | 0.871 | 0.989 | 0.963 |
| dense, then Jev alone | 0.921 | 0.950 | 0.934 |
| **dense, then Jev blend (chosen)** | **0.950** | **0.968** | **0.968** |

Why each one was kept or dropped:

- **Sparse (BM25) dropped.** It lost the most on the harder queries (nDCG@10 0.950 → 0.874):
  plain-language job descriptions have few of the exact words a resume uses.
- **Hybrid (dense + sparse) dropped.** No gain over dense alone (nDCG@10 0.948 vs 0.950), with an
  extra index to keep.
- **Cross-encoder rerankers dropped.** We compared ms-marco MiniLM (L6, L12) and jina (tiny, turbo).
  The best gain (nDCG@10 +0.013) was within noise, cost about 1.2 to 1.7 seconds per search on CPU,
  and only judges similarity: it cannot check a must-have or a level.
- **Jev alone dropped.** Re-ordering purely by Jev's fit score was less reliable (MRR 1.00 → 0.95),
  because it ignores how well the passage matched the search.
- **Dense + Jev blend chosen.** 0.7 × Jev's fit + 0.3 × dense position raised p@5 from 0.893 to
  0.950 and nDCG@10 from 0.950 to 0.968, and was never worse than dense on any query type. Jev
  also answers typed questions (yes or no per must-have, 0 to 4 for fit), so the same model drives
  ranking v2's per-must-have checks; that lifted the right experience level in the top 3 from
  0.667 to 0.883 (notebook section 13).

The rest of the pipeline was chosen the same way:

| Choice | Alternatives tried | Why |
|---|---|---|
| Chunking by section and job entry, then LangChain's recursive splitter (900 / 100) | LangChain `SemanticChunker`, fixed-size chunks | Semantic chunking scored the same (p@5 0.777 vs 0.780 on 300 resumes) but took 669 s instead of 0.2 s |
| bge-small embeddings, run locally | OpenRouter `qwen3-embedding-8b` | Free, no network call or rate limit, no resume text sent out, 384 instead of 4,096 dimensions |
| Passages that name the requirement first (screening) | Top passages by similarity only | Skills a candidate has, found: 0.880 → 0.976 (notebook section 17) |

### Other key decisions and why

Each model was picked by running the candidates on the same task in the notebook and comparing
output quality, failures and cost.

| Decision | Chosen | Alternatives tried | Why (measured) |
|---|---|---|---|
| Benchmark data | 100 synthetic resumes written from specs in code | Kaggle resume dataset; Hugging Face resume/JD fit dataset | Kaggle had only a category label (no real fit), messy categories and real names leaking into the text. The Hugging Face set reuses every test resume in its training split. Specs give known answers for every person (the golden set), for about $0.02. |
| JD Analyst model | Gemini 2.5 Flash Lite, free Nemotron as backup | Solar Mini 4.5 | On 11 JDs (notebook section 16) search quality was the same, but Solar marked almost every requirement a must-have (HR 9 of 9, UX 7 of 7), mislabelled seniority and returned "0-0 years" on one JD. About $0.0003-0.0009 per JD. |
| Interview agent model | Solar Mini 4.5, DeepSeek V4 Flash (pinned version) as backup | Gemini 2.5 Flash Lite; an unpinned DeepSeek alias | Notebook section 15: Solar wrote the most specific questions and was the fastest and cheapest (about 26 s, 6 tool calls, $0.0003 per plan). Gemini wrote generic questions, went over the question limit, cost $0.0032 per plan (about 10 times Solar) and once failed with a 502. The unpinned DeepSeek alias failed 1 of 2 runs (it ran out of output space), so the backup is a pinned version. |
| Invite writer model | Solar Mini 4.5 (reasoning off), Gemini as backup | Gemini 2.5 Flash Lite | Notebook section 18, 16 drafts each: both passed every check, but Solar's emails scored higher on Jev's tone review (3.80 vs 3.60 out of 4) at a seventh of the cost. With reasoning on, Solar sometimes ran out of output space, so it is switched off for this task. |
| Judge and reranker | Jev (`typesafe/jev-1.14`) | Asking a chat model to score in prose; cross-encoders | Jev returns typed answers (a probability for yes or no, a 0-4 score with confidence), so routing ("not enough evidence", "needs review") is done in code instead of by parsing text. About $0.00002 per call. |
| Ranking | Ranking v2: score added up in code, years worked out in code | First version: 0.7 x Jev fit + 0.3 x search rank | The first version ranked a 6-year developer first for a 1-3 year job. v2 checks each must-have separately and adds a strict experience penalty (0.25 per year above the range, 0.34 per year below): the right level in the top 3 rose from 0.667 to 0.883. |
| Years of experience | Worked out in code from the resume's own statement or its job dates | Asking a model | A model's count can't be checked; code is exact, free and the same every time. |
| Tools | MCP tools for the Interview agent only | Tools for every agent | The JD Analyst, search and screening are fixed steps, so code calls them directly, which is cheaper and easier to test. The Interview agent decides what to look up, so it gets tools, behind budgets and server-side approval checks. |
| Human approvals | Two `interrupt()` pauses: shortlist, then invites | Fully automatic | Hiring decisions and emails to people are high-stakes and hard to undo, so a person approves both, and edits are re-checked in code. |

### Golden set

The golden set is **112 fictional people** whose right answers are known before any search runs.
It is every candidate in the index: the release gate checks that each indexed person is in the
golden set and each golden-set person is indexed (112 = 112).

| Part | People | How the answers are known | File |
|---|---|---|---|
| Generated resumes | 100 (10 roles x 5 levels x 2) | Written from specs in code: true role, years, skills, one extra skill | `data/synthetic/specs.json` |
| AI-engineer profiles | 12 | Labelled by hand for one job, "AI Engineer - Retrieval & Evaluation (3-5 years)": grade 2 = shows all three must-haves (a Python FastAPI service, RAG with a vector index, retrieval measured on labelled questions), 1 = some of them, 0 = another specialty; each grade has its reason | `data/demo_ai/golden.json` |

The two parts sit in separate files because they were made differently, but setup loads both, and
every search runs against all 112, so each part competes with the other. What each test uses:

| Used for | Ground truth |
|---|---|
| Search quality (10 role queries) | The 10 resumes written for a role are the relevant results for its query |
| Ranking by experience | The person's true years must fall inside the job's range |
| AI Engineer job | Graded 2/1/0; exactly 3 people are both strong fits and inside 3-5 years |
| Screening agents (5 labelled candidates, one per role: backend, DevOps, HR, accountant, data analyst) | Their own skills must be credited; another role's skills must not be |
| Hard queries (28, in the notebook) | Hand-written queries with the candidates that should come first |

### Measured results

From the full release gate, `uv run python -m talentforge.evaluate` (3 December 2026: 12 metrics
and 63 checks, all passing, $0.02 of Jev calls), and the notebook experiments in
`notebooks/workbench.ipynb`:

| What | Result | How it was measured |
|---|---|---|
| Dense search, p@5 | **1.000** (gate ≥ 0.85) | 10 role queries against the golden set |
| Dense search, recall@10 | **1.000** (gate ≥ 0.80) | same |
| Dense search, MRR | **1.000** (gate ≥ 0.90) | same |
| Ranked search: right role in the top 3 | **1.000** (gate ≥ 0.90) | 20 scorecards (10 roles, junior and senior), 60 top-3 slots |
| Release gate: right experience level in the top 3 | **0.872** (gate ≥ 0.80) | 20 role scorecards; 41 of the 47 slots the golden set allows* |
| AI Engineer job: nDCG@10 | **0.969** (gate ≥ 0.80) | AI Engineer job, graded 2/1/0, all 112 candidates compete |
| AI Engineer job: relevant people in the top 10 | **8 / 8** (gate ≥ 0.75) | same |
| AI Engineer job: strong fits with 3-5 years in the ranked top 3 | **3 / 3** (gate ≥ 0.66) | ranking v2 + Jev |
| Screening agents: real skills credited | **15 / 15** (gate ≥ 0.80) | 5 labelled candidates, real screening graph and Jev |
| Screening agents: another role's skills left uncredited | **10 / 10** (gate ≥ 0.90) | same |
| Interview questions judged relevant | **0.930** (gate ≥ 0.70) | 20 questions from the latest 3 plans, Jev as an LLM judge |
| Interview questions judged fair | **0.979** (gate ≥ 0.90) | same; an LLM's judgement, not an independent fairness audit |
| Notebook experiment: right experience level in the top 3, ranking v1 → v2 | 0.667 → **0.883** | 10 job descriptions, notebook section 13 |
| Ranking v2: nDCG@10 | 0.909 → **0.954** | same |
| Screening: skills the person has, found | 0.880 → **0.976** | 20 candidates, 200 checks, notebook section 17 |
| Release gate checks | **63 / 63 pass** (full run) | guardrails, agent paths, security, policy, SMTP rails, index scan |
| Resume index: chunks with contact details or AI instructions | **0 of 581** | full index scan |

\* The golden set has only 2 people with 1-2 years in each role, so a junior query can get at most
2 of its top 3 right; the best possible raw score is 47 / 60. Measured against all 60 slots, the
raw score is 0.683. The weakest queries were junior data analyst (0 of 2) and senior backend
engineer (1 of 3): both returned people from the right role with the wrong years.

0.872 and 0.883 come from two different experiments. 0.883 is the notebook comparison of ranking
v1 and v2 on 10 job descriptions. 0.872 is the release gate's own test on 20 role scorecards
(junior and senior), scored against the slots the golden set allows.

On the AI Engineer job, plain dense search put the staff engineer (a strong fit, but 9 years) 4th; ranking
v2's experience penalty moved him to 5th, behind the three strong fits with 3-5 years, which then
fill the top 3.

Each role in the benchmark uses its own vocabulary, so the role queries are easy and score 1.000.
The 28 harder queries in the notebook (roles that sit close together) are where the methods were
told apart, and where reranking and passage choice made the differences above.

### Cost of one complete hiring run

Measured from the token and cost ledger (`llm_usage`) for the AI Engineer job on the hosted app:
one job description, a search, 3 candidates screened, one interview plan and the invites.

| Step | Model calls | Tokens | Cost |
|---|---|---|---|
| JD Analyst + injection check | 2 | 1,546 | $0.00033 |
| Search: Jev checks the top 20 candidates | 20 | 21,279 | $0.00089 |
| Screening 3 candidates, including the Reviewer agent's rechecks | 34 | 20,420 | $0.00114 |
| Interview plan for one candidate | 4 | 14,635 | $0.00030 |
| Outreach: invites drafted and reviewed by Jev | 6 | 4,155 | $0.00013 |
| **Total** | **66** | **62,035** | **$0.0028** |

Each job's running total is shown in the UI's sidebar.

## Reliability and production engineering

- **Durable state.** Checkpointed graphs, two `interrupt()` gates and resume after failure (see
  [LangGraph workflows](#langgraph-workflows)), plus idempotent sends.
- **Failure handling.** Every model call has a timeout and retries, and backup models are
  configured. A 402 "out of credits" is shown clearly, and the run stops with its state saved.
- **Agent guardrails.** The Interview agent has step, time, tool-call and token budgets. Repeated
  calls are blocked, IDs are pinned, and the output is checked for citations and protected
  attributes. Invite drafts are checked in code for scores, promises, contact details and leaked
  interview-plan text.
- **Observability.** Langfuse traces every graph, node, model call and tool call, with emails,
  phones, IDs and names redacted. Structured logs complete the picture.
- **Token and cost tracking.** The `llm_usage` ledger has one row per model operation, and the UI
  shows each job's running cost.
- **Live progress.** The graphs run with `graph.stream(stream_mode="updates")`. Every finished
  node, every parallel worker and every Interview-agent tool call becomes an event. The UI shows
  them as a live timeline: "Coordinator handed 5 candidates to parallel workers → Screened
  Neha Iyer: proof for 7 of 9 → Validator → Paused: waiting for your approval".
- **Evaluation and release gate.** `python -m talentforge.evaluate` exits non-zero on any failure.
  It checks:
  - **Retrieval:** recall@10, p@5, MRR and ranking level@3.
  - **Screening agents:** they run on labelled candidates. Their own skills must be credited
    (≥ 0.80) and another role's skills must not be (≥ 0.90). Every cited passage must belong to
    the candidate; this checks ownership, not whether the passage proves the requirement (Jev's
    judgement and the recruiter's Proof view cover that).
  - **Agent paths:** coordinator → workers → pause → finish only after approval. Outreach never
    sends before the approval, and a rule-breaking edit is blocked.
  - **Interview plans:** Jev, as an LLM judge, scores each stored plan for relevance and fairness.
  - **Guardrails, security, policy and SMTP safety rails.**
- **CI.** GitHub Actions runs lint, the type check, the offline release gate, the UI build and the
  container build on every push. `.github/workflows/ci.yml` needs no secrets.

## Security

Designed against the OWASP LLM Top 10 and the "Agentic System Design and Reliability Engineering"
reference.

- **Sign-in.** People sign in with a username and password; only salted scrypt hashes are stored.
  Sessions are signed and expire after eight hours by default. Change a user's password or role to
  revoke their sessions. `API_TOKEN` remains available for scripts and signs in as admin. With no
  user or token configured, the API fails closed. Wrong passwords and tokens are throttled.
  Responses carry security headers and request bodies are size-limited.
- **Roles.** Viewers can read jobs, screening, interview and outreach results. Recruiters can also
  create jobs, search, run screening, approve shortlists, plan interviews and approve outreach.
  Admins can do everything recruiters can, plus view the Audit page. The API enforces every
  permission; hiding or showing a UI control is not the security boundary.
- **Policy engine** (`policy.py`). Every route declares an action. Unknown actions are denied.
  Approvals need the recruiter role. Paid actions are rate-limited per user and stop at a per-job
  spend cap.
- **Audit log.** Every decision gets an `audit_events` row; if the row can't be written, the action
  is refused. `GET /api/audit/summary` shows the denial rate and the approval-rejection rate.
- **Untrusted text: layered mitigation, not a guarantee.** A pattern check removes sentences that
  look like instructions to an AI from job descriptions and withholds such passages from resume
  evidence; Jev flags likely injection in JDs; every prompt tells the model that data is not
  instructions. If something gets past those, the damage is limited: agents have no write tools,
  the MCP server only serves approved runs, outputs are checked in code, and a person approves
  every shortlist and email.
- **Data scope and privacy.** Qdrant holds only masked text, and every search is filtered by tenant
  and status. Contact details stay in Postgres and are read only at send time.
- **Real email, safely.** SMTP sends only after the second approval and only through the
  idempotent ledger.
  - **Redirect:** `EMAIL_REDIRECT_TO` sends every invite to one test inbox.
  - **Allowlist:** `EMAIL_ALLOWED_RECIPIENTS` refuses any other address.
  - **No double sends:** connection failures are retried, but a failure after the message was
    handed over is marked "unconfirmed" and never resent automatically.

## Technology choices

| Need | Choice | Why |
|---|---|---|
| Orchestration | LangGraph 1.x, `Send` fan-out, `interrupt()`, Postgres checkpointer | Parallel workers, durable pauses, resume |
| Agents | LangChain `create_react_agent`, structured output | Tool calling with budgets; typed scorecards |
| Tools | Own MCP server (FastMCP) + `langchain-mcp-adapters` | Access checks enforced on the server, not in the prompt |
| Models | OpenRouter: Gemini 2.5 Flash Lite (JD), Solar Mini (interview, invites), DeepSeek and Nemotron as backups | The lowest-cost models that passed comparative evaluation in the notebook |
| Judging | Jev (`typesafe/jev-1.14`) decisions API, through the same OpenRouter key | One model in three jobs: reranking search results, judging each screening requirement, reviewing invites and interview plans. Calibrated yes/no and 0-4 answers, so routing is done in code, not by parsing prose |
| Vector DB | Qdrant Cloud + `langchain-qdrant` | Payload filters (candidate, tenant, status) |
| Embeddings | BAAI/bge-small-en-v1.5 via FastEmbed | Local, free, good recall on resumes |
| Database | Neon Postgres, SQLAlchemy, Alembic | App data, checkpoints, ledgers |
| Observability | Langfuse | LangChain callback handler, masking hook |
| API / UI | FastAPI; React + Vite + TypeScript | Typed end to end |
| Email | `smtplib` (STARTTLS / SSL) behind the sends ledger | Any SMTP provider: Brevo on the hosted app, Gmail locally; dry run by default |
| Delivery | Docker (multi-stage), GitHub Actions, Render blueprint | One container serves API + UI |

## Project structure

```
talentforge/
  src/talentforge/
    agents/        jd_analyst.py, interviewer.py, reviewer.py
    screening/     LangGraph screening graph + service
    outreach/      LangGraph outreach graph, drafting, checks, slots, .ics, send gateway
    retrieval/     discovery, ranking v2, experience, Jev client
    ingestion/     loader, cleaning, PII masking, sections, chunking
    indexing/      embeddings, Qdrant store
    db/            models, sessions, checkpointer, seed
    api/           routes, auth, audit/policy dependency, schemas
    evaluation/    guardrail, security, policy, retrieval and agent checks
    mcp_server.py  read-only MCP tools for the Interview agent
    policy.py      policy engine     security.py   injection, redaction, scope filter
    progress.py    live progress events for the UI timeline
    observability.py  Langfuse       main.py       FastAPI app
    ingest.py, discover.py, evaluate.py, synthetic.py   command-line tools
  frontend/        React UI (6 steps)
  migrations/      Alembic 0001-0006
  notebooks/workbench.ipynb   every experiment, run before code moves to src/
  data/synthetic/  100 generated resumes (specs, text, PDF)    data/demo_ai/  12 hand-labelled profiles
  docs/PROJECT_PLAN.md        decisions, evidence and status
  Dockerfile, docker-compose.yml, render.yaml, .github/workflows/ci.yml
```

## Run locally

The hosted app is already set up, with the 112 candidates in Postgres and their resumes indexed in
Qdrant, so judges only need the demo accounts above. These steps are for running TalentForge
on your own machine with your own database and keys.

Prerequisites: Python 3.12+, [uv](https://docs.astral.sh/uv/), Node 20+, and accounts for a
Postgres database (Neon or local), Qdrant (Cloud or local), OpenRouter (one key covers the chat
models and Jev; add a few dollars of credit) and, optionally, Langfuse.

```powershell
cd talentforge
uv sync                                   # Python dependencies
cd frontend; npm install; cd ..           # UI dependencies
Copy-Item .env.example .env               # then fill in the database, Qdrant and OpenRouter keys

uv run python -m talentforge.db.seed      # tables, LangGraph checkpoints, 112 candidates
uv run python -m talentforge.ingest       # index all 112 into Qdrant (no model calls)
uv run python -m talentforge.users set admin admin --generate   # prints the password once
```

Add a recruiter and a viewer the same way (`users set asha recruiter --generate`). After the
ingest, set `QDRANT_SCOPE_FILTER=true` in `.env` so every search is filtered by tenant and status.

### Start

```powershell
# terminal 1: API
uv run python -m uvicorn talentforge.main:app --port 8000
# terminal 2: UI, then open http://localhost:5173 and sign in with your username and password
cd frontend; npm run dev
```

Other commands:

- `uv run python -m talentforge.users list|set|remove`: manage sign-ins. A new password or role
  takes effect after an API restart and signs that person out everywhere.
- `uv run python -m talentforge.discover "senior backend engineer"`: search from the terminal.
- `uv run python -m talentforge.evaluate --offline`: the free release gate. It covers guardrails,
  security, policy, the agents' paths and the SMTP rails.
- `uv run python -m talentforge.evaluate --no-jev`: adds the index scan and retrieval recall.
- `uv run python -m talentforge.evaluate`: everything, plus ranking, screening accuracy and the
  interview judge. It costs about $0.02 of Jev calls.
- `uv run python -m talentforge.mcp_server`: the MCP server on its own (the API starts it for the
  Interview agent).
- `uv run python -m ruff check src migrations` and `uv run python -m mypy`: lint and type check.

## Docker and deployment

```powershell
docker compose up --build        # API + UI on http://localhost:8000, using your .env
```

**Deploy to Render:** push the repository, then in Render choose New → Blueprint and select it.
`render.yaml` creates the web service, and you fill in the secrets in the dashboard. Render
generates an `API_TOKEN` for admin API access; create password users with `API_USERS` in the
dashboard or the CLI before deploying. Any Docker host works the same way: one container, port
`$PORT` (default 8000), with migrations applied at start.

## Limitations

- **Benchmark, not real-world evidence.** All 112 people are fictional, and the 100 generated
  ones use distinct vocabulary per role, so scores run high; the harder notebook queries show the
  differences. Using this for real hiring would need its own validation: bias testing on real
  applicant data, a privacy review and legal compliance checks.
- **LLM-judged quality.** Interview relevance and fairness are scored by Jev, an LLM. That is a
  useful signal, not an independent fairness audit.
- **Live progress is polled.** The UI asks every 0.7 s while a step runs, and events are kept in
  memory per process. The current deployment runs a single API worker, so this works; several
  workers would need Redis pub/sub.
- **In-memory limits.** Rate limits and throttling live in memory: they reset on restart and
  work per process. Use Redis before running several workers.
- **Indirect prompt injection.** The instruction check is a pattern match, so injected text
  phrased in a way it misses can still reach a model. The other layers limit the damage: no write
  tools, server-side approval checks, output checks and two human approvals.

## Dependencies and contributions

Open-source libraries: LangGraph, LangChain (core, openai, qdrant, community, mcp-adapters), MCP
Python SDK, FastAPI, SQLAlchemy, Alembic, psycopg, qdrant-client, FastEmbed, PyMuPDF, ftfy,
icalendar, Langfuse, pydantic-settings, React, Vite. The full list with versions is in
`pyproject.toml` and `frontend/package.json`.

Written for this project: the agents and graphs, the MCP server, ranking v2, passage selection, PII
masking, the policy engine and audit log, the guardrails, the evaluation gate and the UI.
