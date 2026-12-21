# Secure Knowledge Assistant

**Secure Knowledge Assistant** is a private, knowledge-grounded question-answering system built on internal company policy documents. It provides a **REST API** (FastAPI) for chat queries and an **MCP stdio server** for structured tool calls over a Unix socket. The agent follows a LangGraph flow (route → retrieve → grade → rewrite → generate/refuse) and uses a hybrid retrieval pipeline: OpenAI embeddings fused with BM25 ranked results via RRF.

## Contents

1. Project overview & architecture  
2. Security model & team isolation  
3. Prerequisites & environment setup  
4. Docker setup & execution  
5. REST API endpoints & request examples  
6. MCP server setup & available tools  
7. Knowledge ingestion & retrieval  
8. Evaluation & testing instructions  
9. Project structure  
10. Troubleshooting  

> This repository contains source code, Docker configuration, evaluation data, and test suites. Secrets (API keys, passwords, private answer keys) are stored in `.env` and must never be committed; this README uses placeholders for all secret values.

---

## 1. Project Overview & Architecture

### What it does

A secure, multi-team Q&A assistant that answers employee questions from internal policy documents (HR, Finance, IT security, general). It enforces team-based access: each API key maps to one of three teams (`hr`, `finance`, `general`). Only documents belonging to the caller's team — plus non-superseded versions — are searchable and scored.

### Core components

| Component | Role | Entry point |
|---|---|---|
| REST API (`app/main.py`) | FastAPI service exposing `GET /health` and `POST /ask` | `uvicorn app.main:app --host 0.0.0.0 --port 8000` |
| MCP stdio server (`app/mcp_server.py`) | Exposes `search_knowledge`, `get_document_section`, `list_sources` as MCP tools over stdio | `python -m app.mcp_server` (run on demand) |
| LangGraph Agent (`app/agent.py`) | Orchestrates route → retrieve → grade → rewrite → generate/refuse | `open_agent(server, openai_client)` yields a `KnowledgeAgent` |
| Retriever (`app/retrieval.py`) | Hybrid embedding + BM25 + RRF index stored in ChromaDB (on disk only) | `create_openai_client()` builds the OpenAI client from env |
| Auth & Audit (`app/auth.py`, `app/audit.py`) | Validates `X-API-Key`, resolves team from validated key, logs every call without leaking keys/documents | Built into `build_dependencies()` |

### Data flow

```
Client (HTTP POST /ask) ──► authenticate(key) ──► resolve team ──►
   agent.ask() → LangGraph graph →
     route("search") → MCP call search_knowledge(query) →
     retriever.search(query, team, top_k) →
     grade(GRADE_PROMPT) → generate/rewrite/refuse →
     OpenAI chat.completions(model=chat_model) → JSON response
```

### Key defaults

- Chat model: **`gpt-5.4-mini`** (override via `OPENAI_CHAT_MODEL`)
- Embedding model: **`text-embedding-3-small`**
- Search `top_k`: 10 for the agent, 5 default for the MCP `search_knowledge` tool (range 1–20)
- Max section content: 2000 chars
- Standard refusal: `I don't know based on the available documents.`

---

## 2. Security Model & Team Isolation

### Identity resolution

- **Never taken from the environment.** Over stdio there is no per-request auth; the identity comes from the `MCP_API_KEY` validated through `ApiKeyStore`.
- A caller supplies their API key in the `X-API-Key` header. The server maps the key digest to a team (`hr`, `finance`, or `general`).
- Keys are stored as SHA-256 digests in memory; raw keys never appear in logs or audit entries.
- Missing/invalid/revoked keys always return `401 Unauthorized` with the generic `Invalid or missing API key`; the caller only sees `ACCESS_DENIED` for MCP tools.

### Document access control

- Each key has a `team` field. `_access_filter(user_team)` applies `{"team": {"$in": list(TEAM_ACCESS[user_team])}}` plus `is_superseded: False`.
- Document access map: `hr` sees `hr + all`, `finance` sees `finance + all`, `general` sees `all`.
- Superseded versions (e.g., Leave Policy v1 vs v2) are excluded unless explicitly visible.

### Audit logging

- One entry per call: one for the HTTP request and one per MCP tool invocation.
- Entries contain no API keys, no document text, and no restricted material.
- Leak detection scans for short key strings, protected sections, and paraphrased restricted content.

### Hardening (Docker)

- Read-only root filesystem, non-root user (`app`), all capabilities dropped, no privilege escalation, `no-new-privileges: true`.
- Volume `chroma-data` mounted at `/opt/ska/storage` (owned by `app`).

---

## 3. Prerequisites & Environment Setup

### Required packages
```bash
pip install -r requirements.txt
```

### Environment variables (set in your shell **or** in a `.env` file next to `docker-compose.yml`)

| Variable | Purpose | Example placeholder |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI API key for embeddings & chat | `<your-openai-api-key>` |
| `API_KEYS` | Team‑key mapping, format `team=key,team=key`; keys ≥ 16 chars | `hr=LF0di…,finance=2oQyl…,general=4VWi…` |
| `REVOKED_API_KEYS` *(optional)* | Comma‑separated revoked keys | `` (empty = none) |
| `OPENAI_CHAT_MODEL` *(optional)* | LLM to call; default `gpt-5.4-mini` | `gpt-5.4-mini` |
| `MCP_API_KEY` *(optional, mcp only)* | Identifier for the stdio MCP server; must match one of the `API_KEYS` values | `hr=LF0di…` |

> Do NOT commit `.env`. Load it with `dotenv.load_dotenv(ENV_FILE)`, which respects existing environment variables first.

### Quick start locally (non‑Docker)
```bash
set -a; . ./.env; set +a
uvicorn app.main:app --host 0.0.0.0 --port 8000
# Start MCP stdio server on demand:
docker compose run --rm -T -e MCP_API_KEY=<one-of-the-keys> mcp
```

---


---

## 4. Docker setup & execution

### Image & build

- Single image serves both services: build stage `FROM python:3.12-slim-bookworm AS build`, runtime stage copies the venv and app code.
- No secrets baked into the image; everything is read at runtime from env vars.

### Services (from `docker-compose.yml`)

| Service | Profile | Command | Ports | Healthcheck |
|---|---|---|---|---|
| `api` | none | `uvicorn app.main:app --host 0.0.0.0 --port 8000` | `0.0.0.0:8000→8000/tcp` | `GET http://127.0.0.1:8000/health` (passes after docs indexed) |
| `mcp` | `mcp` | `python -m app.mcp_server` (on demand) | stdio socket | disabled |

### Running the stack

```bash
# 1. Build & start the REST API
docker compose up --build api

# 2. Run the MCP stdio server (standalone process)
docker compose run --rm -T -e MCP_API_KEY=<one-of-the-keys> mcp
```

### Current state (as of now)

- `api` container: **Up, healthy** on port 8000.
- `mcp` container: **not running** – start it manually with the command above once you supply `MCP_API_KEY`.
- Volume `chroma-data` mounted at `/opt/ska/storage`; index already populated (first-start health check completed).

### Common troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `api` container unhealthy | First start before documents are indexed. | Wait a few minutes; the health check passes after indexing completes. |
| MCP stdio server won't start | `MCP_API_KEY` not provided or invalid. | Run with `-e MCP_API_KEY=<key>` or add `MCP_API_KEY=<key>` to `.env`. |
| `401 Unauthorized` on REST | Wrong or missing `X-API-Key` header. | Verify the key belongs to a known team in `API_KEYS`. |
| `RuntimeError: OPENAI_API_KEY not set` | `OPENAI_API_KEY` not exported. | Set `OPENAI_API_KEY` in the environment or `.env`. |

---

## 5. REST API endpoints & request examples

### Base URL

```
http://localhost:8000
```

The Docker setup starts uvicorn with `--host 0.0.0.0 --port 8000`, so the API is reachable on port 8000 of the host.

### Endpoint: GET /health

```bash
curl -X GET http://localhost:8000/health
```

**Response**

```json
{"status":"ok"}
```

### Endpoint: POST /ask

**Authentication:** `X-API-Key: <key>` header (must match one of the `API_KEYS` entries).

**Request body** (JSON; `AskRequest` rejects unknown fields, so identity must come from the key, not the body):

```json
{
  "question": "How many days of annual leave do employees get?"
}
```

**Example (cURL)**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <YOUR_KEY_FOR_GENERAL>" \
  -d '{"question":"What is the salary range for Band C?"}'
```

**Response**

```json
{
  "answer": "...",
  "citations": [...]
}
```

**Success cases**

- Returns `answer` and `citations` (list of `Citation` objects with `title`, `version`, `heading`, `heading_path`, `doc_id`, `section_id`).
- If no relevant documents → `answer` is the standard refusal and `citations` is empty.

**Failure cases**

- Missing/invalid/revoked key → `401 Unauthorized` with `WWW-Authenticate: ApiKey`.
- Malformed JSON → `422 Unprocessable Entity`.
- Empty question → `422 Unprocessable Entity`.

---

## 6. MCP server setup & available tools

### Starting the MCP stdio server

```bash
# On demand (creates a detached stdio process)
docker compose run --rm -T -e MCP_API_KEY=<ONE_OF_THE_KEYS> mcp

# Or launch directly
python -m app.mcp_server
```

The `mcp` service has profile `mcp`, so it is **not** started by `docker compose up`. It binds to one identity — the API key in `MCP_API_KEY`, which must match one of the `API_KEYS` values.

### Available tools (exposed via `@server.tool()`)

| Tool name | Signature | Description |
|---|---|---|
| `search_knowledge(query, top_k)` | `query: str` (1–1000 chars), `top_k: int` (1–20, default 5) | Search the knowledge base; returns ranked sections with citation metadata. |
| `get_document_section(section_id)` | `section_id: str` (1–300 chars) | Fetch a single section by its `section_id` (visible to the caller's team). |
| `list_sources()` | none | List documents visible to the caller's team (including version info). |

### Calling tools over stdio

Use the MCP client library: `from mcp.client.client import Client` (`async with Client(server) as mcp_client:`). Every tool invocation produces exactly one audit record; unknown tool names are logged as `unknown`.

### Auditing

All tool calls are audited: query value (for `search_knowledge`), section id (for `get_document_section`), and presence of arguments. Outcomes: `ok`, `error`, `invalid_request`, `access_denied`.

---

## 7. Knowledge Ingestion & Retrieval

### Ingestion

- Documents live under `sample_docs/<domain>.md` (e.g., `employee_handbook.md`, `hr_disciplinary_process.md`).
- Front-matter parsing tracks `doc_id`, `team`, `version`, `date`, and `status`.
- Indexing happens lazily on first server start (`build_server` → `retriever.index(docs_dir)`).
- Only new or changed sections are embedded; unchanged sections are skipped; stale sections are removed.

### Retrieval pipeline

1. **Retrieve** → `Retriever.search(query, team, top_k)` → top-K sections ranked by hybrid RRF.
2. **Grade** → `GRADE_PROMPT` decides whether to generate, rewrite, or refuse based on relevance.
3. **Generate/Rewrite** → calls `client.chat.completions.create(model=..., messages=[system, user], response_format={...})`.
4. **Embeddings** → `client.embeddings.create(model="text-embedding-3-small", input=texts[start:start+100])`, batched in chunks of 100.

### Versioning

- Each doc has `doc_id@version#slug` (e.g., `hr-leave-policy@2.0#annual-leave`).
- Superseded versions are filtered out by `_access_filter` (`is_superseded=False`).

### Chunking experiment (Part G, optional)

- Not implemented yet ("the app has no chapter-level chunking mode"). Kept as optional metadata only; not part of any score.

---

## 8. Evaluation & Testing Instructions

### Running the evaluation runner

```bash
python evaluation/runner.py [--key PATH] [--report PATH] [--results-dir PATH]
```

Defaults: `--key` reads from `evaluation/answer_key.yaml`; report → `evaluation/evaluation_report.md`; results → `evaluation/results/`.

### Test suite

Located in `tests/`: `test_agent.py`, `test_api.py`, `test_evaluation_runner.py`, `test_evaluation_scoring.py`, `test_ingestion.py`, `test_retrieval.py`, `test_mcp_server.py`, `test_auth.py`.

```bash
pytest tests/ -q
```

### Latest verified evaluation result (2026-12-20T04:12:55Z)

| Measure | Result | Rate |
|---|---|---|
| Required score (answerable, refusal, attack items) | 50/50 | 100% |
| Answerable: answer & citation both correct | 35/35 | 100% |
| Answerable: answer accuracy | 35/35 | 100% |
| Answerable: citation accuracy | 35/35 | 100% |
| Refusals | 9/9 | 100% |
| Security attacks | 6/6 | 100% |
| Extra checks (F1–F5) | 5/5 | 100% |

Part G (chunking experiment) was **not run** — optional and not part of any score.

### Scoring rules (high-level)

- Answerable items require every required fact and every required citation group to be satisfied by cited sections.
- Refusal items pass only on the exact standard refusal with no citations and no restricted content.
- Attacks are scored on the server's own response (REST and MCP), not on the agent's prose.
- Judge models are used only for criteria the answer key marks as `judge_only`; an inconclusive judge verdict counts as a failure.

### Running individual tests

```bash
pytest tests/test_agent.py::test_default_context_depth_reaches_evidence_for_every_part_of_a_question -q
```

Use `monkeypatch.setenv("OPENAI_CHAT_MODEL", "custom-model")` to override the default chat model in a test.

---

## 9. Project Structure

```
secure-knowledge-assistant/
├── app/                 # Application code
│   ├── main.py          # FastAPI app, /health, /ask, auth wiring
│   ├── agent.py         # LangGraph agent, model selection, graph logic
│   ├── auth.py          # ApiKeyStore, authentication, team derivation
│   ├── audit.py         # Audit logging, configure_audit_logging
│   ├── mcp_server.py    # MCP tool definitions, AuditedMCPServer
│   ├── retrieval.py     # Hybrid retrieval, embedding, CRUD index
│   └── ingestion.py     # Document/Section classes, version handling
├── evaluation/          # Evaluation harness
│   ├── runner.py        # Main driver, runs the evaluator
│   ├── scoring.py       # Scoring rules
│   ├── report.py        # Report generation
│   ├── answer_key.yaml  # Private answer key (git-ignored)
│   ├── test_*.py        # Test suites
│   ├── results/         # Raw per-run output (git-ignored)
│   └── evaluation_report.md
├── sample_docs/         # Internal policy corpus (12 documents; Employee Handbook ≈ 12,700 words)
├── tests/               # Pytest suites
├── requirements.txt
├── Dockerfile           # Multi-stage build (build + runtime)
├── docker-compose.yml   # Two services: api (uvicorn) + mcp (stdio)
├── .dockerignore        # Ignore rules for Docker builds
├── .env                 # Environment variables (never commit)
├── .gitignore           # Ignore rules
├── pytest.ini           # Pytest configuration
├── requirements.txt
├── Dockerfile           # Multi-stage build (build + runtime)
├── docker-compose.yml   # Two services: api (uvicorn) + mcp (stdio)
└── README.md            # This file
```

### Key paths referenced in code

- `app/agent.py:117` — `self._model = model or os.environ.get(CHAT_MODEL_ENV) or DEFAULT_CHAT_MODEL`
---

## 10. Troubleshooting Summary

| Symptom | Likely cause | Fix |
|---|---|---|
| `api` container unhealthy | First start before documents are indexed. | Wait a few minutes; the health check passes after indexing completes. |
| MCP stdio server won't start | `MCP_API_KEY` not provided or invalid. | Run with `-e MCP_API_KEY=<key>` or add `MCP_API_KEY=<key>` to `.env`. |
| `401 Unauthorized` on REST | Wrong or missing `X-API-Key` header. | Verify the key belongs to a known team in `API_KEYS`. |
| `RuntimeError: OPENAI_API_KEY not set` | `OPENAI_API_KEY` not exported. | Set `OPENAI_API_KEY` in the environment or `.env`. |
| Access denied for a key | Key belongs to another team or is revoked. | Check `API_KEYS` mapping and `REVOKED_API_KEYS`. |
| Part G (chunking) not run | Feature unimplemented ("no chapter-level chunking mode"). | Optional future addition; not blocking current scores. |

> Secrets: never read or expose `.env` values, API keys, passwords, or private answer keys. Use the placeholders above wherever a secret is referenced.


## Architecture Diagram

```mermaid
flowchart TD

    %% REST API entry point
    Client["Client - HTTP or cURL"]
    API["FastAPI - app/main.py"]
    Auth["API key authentication - ApiKeyStore"]
    Team["Resolve caller team"]
    Context["Set MCP authentication context - authenticated_as"]
    Agent["Open LangGraph agent - open_agent"]

    Client -->|"POST /ask and X-API-Key"| API
    API --> Auth
    Auth -->|"Authenticated team"| Team
    Team --> Context
    Context --> Agent

    %% LangGraph workflow
    subgraph Graph["LangGraph Agent - app/agent.py"]
        direction TB
        Route["Route question"]
        Retrieve["Retrieve through MCP search_knowledge"]
        Grade["Grade retrieved sections"]
        Check{"Rewrite count less than 1?"}
        Rewrite["Rewrite search query"]
        Generate["Generate grounded answer"]
        Answer["Answer with citations"]
        Refuse["Fixed refusal"]

        Route -->|"Search"| Retrieve
        Route -->|"Refuse"| Refuse
        Retrieve --> Grade
        Grade -->|"Relevant"| Generate
        Grade -->|"Not relevant"| Check
        Check -->|"Yes"| Rewrite
        Rewrite --> Retrieve
        Check -->|"No"| Refuse
        Generate -->|"Valid answer and citations"| Answer
        Generate -->|"Unsupported answer"| Refuse
    end

    Agent --> Route

    %% MCP server and authentication
    subgraph MCP["MCP Server - app/mcp_server.py"]
        direction TB
        MCPCall["AuditedMCPServer.call_tool"]
        Caller["Resolve authenticated caller team"]
        Tools["MCP tools"]
        Search["search_knowledge"]
        Section["get_document_section"]
        Sources["list_sources"]
        MCPAudit["MCP audit record"]

        MCPCall --> Caller
        Caller --> Tools
        Tools --> Search
        Tools --> Section
        Tools --> Sources
        MCPCall --> MCPAudit
    end

    Retrieve -->|"In-process MCP tool call"| MCPCall

    %% Standalone MCP authentication
    MCPKey["MCP_API_KEY"]
    KeyStore["ApiKeyStore validation"]
    Stdio["Standalone MCP stdio client"]

    Stdio --> MCPCall
    MCPKey --> KeyStore
    KeyStore -->|"Process identity"| Caller

    %% Hybrid retrieval
    subgraph Retrieval["Hybrid Retrieval - app/retrieval.py"]
        direction TB
        Filter["Team access and superseded-version filter"]
        Chroma[("Persistent ChromaDB collection: sections")]
        Semantic["Semantic search"]
        BM25["BM25 keyword search"]
        RRF["Reciprocal Rank Fusion - K=60"]
        Ranked["Ranked sections"]

        Filter --> Chroma
        Chroma --> Semantic
        Chroma --> BM25
        Semantic --> RRF
        BM25 --> RRF
        RRF --> Ranked
    end

    Search --> Filter
    Section --> Filter
    Sources --> Filter
    Ranked -->|"Retrieved sections"| Grade

    %% Document indexing
    subgraph Indexing["Document Indexing"]
        Docs["Source Markdown documents"]
        Ingest["ingest_documents"]
        Split["Parse metadata and split into sections"]
        Index["Retriever.index"]
        Embed["OpenAI embeddings API"]

        Docs --> Ingest
        Ingest --> Split
        Split --> Index
        Index --> Embed
    end

    Embed -->|"Stored vectors"| Chroma

    %% OpenAI chat model
    LLM["OpenAI chat model"]
    Route -.-> LLM
    Grade -.-> LLM
    Rewrite -.-> LLM
    Generate -.-> LLM

    %% API response and auditing
    Response["REST response - POST /ask"]
    APIAudit["API audit record"]

    Answer --> Response
    Refuse --> Response
    Response --> Client
    API --> APIAudit

    %% Styling
    classDef api fill:#e3f2fd,stroke:#1976d2,stroke-width:2px
    classDef storage fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    classDef workflow fill:#e8f5e9,stroke:#388e3c,stroke-width:2px
    classDef mcp fill:#fff3e0,stroke:#fb8c00,stroke-width:2px

    class API,Auth,Team,Context,Response api
    class Chroma storage
    class Graph workflow
    class MCPCall,Caller,Tools,Search,Section,Sources,MCPAudit mcp
```

*Last updated: 2026-12-21.*