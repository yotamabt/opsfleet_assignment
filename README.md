# Retail Data Analysis Chat Assistant

An internal chat agent for non-technical retail executives. Managers ask questions in plain language; the agent retrieves relevant past analyst examples, queries BigQuery, masks PII, generates a professional report, and remembers each manager's preferences across sessions.

---

## 1. Architecture Diagrams

### 1.1 High-Level Design

```mermaid
graph LR
    subgraph UI["Interface"]
        CLI["CLI"]
        API["REST API"]
    end

    subgraph Agent["LangGraph Agent"]
        IC["Intent Classifier"]
        GK["Knowledge Retriever"]
        SQL["SQL Generator"]
        EX["SQL Executor"]
        EC["Error Corrector"]
        PII["PII Masker"]
        RG["Report Generator"]
        MEM["Memory Manager"]
        RM["Report Manager"]
    end

    subgraph Storage["Storage"]
        BQ[("BigQuery")]
        PG[("PostgreSQL")]
        VEC[("pgvector")]
    end

    CLI & API --> IC
    IC -->|analytics| GK --> VEC
    GK --> SQL --> EX --> BQ
    EX -->|error| EC --> SQL
    EX -->|success| PII --> RG
    RG --> PG & VEC & MEM
    MEM --> PG
    IC -->|delete| RM --> PG
    IC -->|other| RG
```

### 1.2 Analytics Query Flow

```mermaid
sequenceDiagram
    participant U as User
    participant DB as PostgreSQL
    participant IC as Intent Classifier
    participant SQL as SQL Generator
    participant BQ as BigQuery
    participant RG as Report Generator

    U->>DB: load manager memory
    DB-->>U: directives + history
    U->>IC: question
    IC-->>SQL: intent = analytics
    SQL->>DB: cosine search for similar past queries
    DB-->>SQL: up to 3 matching question+SQL examples
    SQL->>BQ: generated + validated SQL
    alt error
        BQ-->>SQL: error
        SQL->>BQ: corrected SQL (up to 3×)
    end
    BQ-->>RG: query results (PII masked)
    RG->>DB: save report + store new trio
    RG-->>U: markdown report
```

### 1.3 Deletion & Memory Flows

```mermaid
sequenceDiagram
    participant U as User
    participant IC as Intent Classifier
    participant AG as Agent
    participant DB as PostgreSQL

    Note over U,DB: High-stakes deletion
    U->>IC: "Delete my reports from today"
    IC-->>AG: intent = delete_reports
    AG->>DB: find matching reports
    DB-->>AG: 2 reports found
    AG-->>U: preview list — "Type yes to confirm"
    U->>AG: yes
    AG->>DB: delete (scoped to user_id)
    DB-->>U: Deleted 2 reports

    Note over U,DB: Saving a directive
    U->>IC: "Always include YoY comparisons"
    IC-->>AG: intent = save_memory
    AG->>AG: LLM extracts clean directive
    AG->>DB: atomic JSONB append
    DB-->>U: Got it.
```

---

## 2. Detailed Technical Explanation

### 2.1 Technology Choices

| Component | Choice | Reason |
|---|---|---|
| Orchestration | **LangGraph 0.2** | Native state machine with typed state, conditional edges, and self-correction loops |
| LLM | **Gemini** (default) / **Ollama** | Model selected via `GEMINI_MODEL` env var (default: `gemini-2.0-flash` — update to the latest model). Ollama: fully local fallback, no API key |
| Embeddings | **Gemini text-embedding-004** / **Ollama nomic-embed-text** | Both produce 768-dim vectors; configured via `LLM_PROVIDER` — no separate config needed |
| Data warehouse | **BigQuery** (public dataset) | Given; live schema fetched at startup and cached; pre-flight validates all identifiers |
| Vector store | **PostgreSQL + pgvector** (prototype) → **Vertex AI Vector Search** (production) | Zero extra infra in prototype; same PostgreSQL instance as reports and memory |
| Reports store | **PostgreSQL** | Transactional deletes, per-user scoping, full-text `LIKE` search |
| Manager memory | **PostgreSQL** (`manager_memory` table, JSONB) | Atomic JSONB append for directives; single DB instance for entire stack |
| Persona store | **Firestore** (production) / `AGENT_PERSONA` env var (prototype) | Env var allows non-dev update via Cloud Run console without redeployment |
| CLI | **Rich** | Markdown rendering, spinners, panels — zero UX friction |
| Observability | **Structured JSON file logs** + **LangSmith** (optional) | Logs decoupled from terminal UI; each node emits structured fields: `node`, `intent`, `row_count`, `retry_count`, `error_type`, `golden_matches` |

### 2.2 How It Works

---

#### SQL Generation and the Knowledge Base

Every analytics query follows the same path: classify intent → retrieve examples → generate SQL → execute → mask PII → generate report.

Before writing any SQL, the agent embeds the manager's question and searches the Golden Knowledge base — a PostgreSQL table of (question, SQL, report) trios stored as 768-dimensional vectors. The search uses pgvector's cosine distance operator (`<=>`); results with similarity below 75% are discarded, and up to 3 matching trios are passed into the SQL generation prompt as few-shot examples (question and SQL only — the report is not included). This dramatically reduces hallucinated table names and teaches the LLM domain-specific patterns like always filtering `status = 'Complete'` for revenue queries.

The knowledge base starts with 12 hand-crafted expert trios covering the most common retail analytics patterns (see `scripts/seed_knowledge.py`). After every successful query, the agent stores the new (question, SQL, report) trio automatically — so the system gets better with every manager interaction. In production this would route through a human review gate before the trio is promoted.

SQL generation also includes a date-function reference to prevent dialect confusion (BigQuery uses `EXTRACT(QUARTER FROM ts)`, not MySQL's `QUARTER(ts)`), plus the live schema fetched from BigQuery at startup.

---

#### Safety and PII

The agent is designed so that sensitive data cannot reach the manager's screen, even if they ask for it directly.

Every message is classified before anything else happens. Non-analytics intents (`general`, `schema_info`, `list_reports`, etc.) never touch BigQuery at all. For analytics queries, the raw results pass through the `mask_pii` node before the report generator sees them. This applies two passes: a column-name blocklist (`email`, `first_name`, `last_name`, `street_address`, etc.) and a regex scan of every string value for email and phone patterns, catching PII that leaks through computed or aliased columns.

All database operations — report save, list, delete, memory read/write — are scoped by `user_id`. There is no path that lets one manager read or delete another's data.

The LLM-generated SQL string is sent directly to the BigQuery client; the manager's natural-language input is never concatenated into a query string, so SQL injection is not a concern. The known gap is adversarial prompt injection — production mitigations would include a dedicated safety-classifier pass and output filters.

---

#### Per-Manager Memory

Each manager has a single row in the `manager_memory` table with four columns:

| Column | Type | Contents |
|---|---|---|
| `directives` | JSONB `[]` | Explicit instructions the manager asked to be remembered |
| `conversation_history` | JSONB `[]` | Last 20 messages, restored on next login |
| `learned_context` | TEXT | LLM-inferred preference profile, updated after each analytics turn |
| `preferences` | JSONB `{}` | Reserved for future structured use |

Memory is built three ways:

**Explicit directives** — when the manager says something like *"Remember to always include YoY comparisons"*, the `save_memory` intent extracts a clean directive and appends it atomically to `directives[]` using a single `INSERT … ON CONFLICT DO UPDATE` statement with PostgreSQL's `@>` containment check and `||` append. There is no read-modify-write race.

**Inferred preferences** — after every analytics turn, the LLM is called with the conversation so far, the latest question, and the report excerpt. It writes a 3–5 sentence preference profile that replaces `learned_context`. Over time this captures recurring patterns — preferred metrics, time horizons, level of detail — without the manager having to spell them out.

**Conversation continuity** — the last 20 messages are persisted after every exchange. On next login, the last 10 are passed to every graph invocation so follow-up questions work across sessions.

Everything in the memory record is compiled into a `manager_context` block and injected into the SQL generation and report generation prompts. The SQL correction prompt is intentionally left without this context — keeping it minimal (schema + error + original question) makes self-correction more reliable.

---

#### Report Library and Deletion

Every analytics result is automatically saved to the `reports` table in PostgreSQL. Managers can list, search, and delete their own reports. There is no cross-manager visibility.

Deletion is treated as high-stakes. When a delete request comes in, the agent parses the criteria with a regex (no LLM round-trip), finds matching reports, and returns a preview list along with a confirmation flag. The graph run completes normally; the CLI detects the flag and gates the next input, waiting for an explicit `yes` before calling `delete_reports()`. Anything other than `yes` cancels without touching the data. In a production API, LangGraph's `interrupt_before` with thread checkpoints would allow this same flow across stateless HTTP requests.

---

#### SQL Resilience

Bad SQL is caught in two places. Before any BigQuery call, a pre-flight validator checks that all table references are fully-qualified backtick-quoted 3-part paths, and that column references exist in the live schema. Validation failures go straight to the correction prompt — no network round-trip.

If a query reaches BigQuery and fails, the self-correction loop kicks in:

```
generate_sql → execute_sql ──(error)──→ correct_sql ──(retry < 3)──→ execute_sql
                                                      ──(retry ≥ 3)──→ error_response
                            ──(fatal)──→ error_response   (auth/IAM/quota — never retry)
                            ──(empty)──→ friendly zero-row message
```

Fatal errors (auth, IAM, billing, quota) are tagged and routed directly to an error response — retrying them would just waste tokens. Each correction attempt includes the full live schema so the LLM can see exactly which column names are valid.

Dependencies degrade gracefully: if the schema fetch fails at startup, the agent falls back to a hardcoded schema definition. If embedding fails, SQL generation continues without few-shot examples. If knowledge store writes fail, they are logged and skipped — the report still reaches the manager.

---

#### Observability

Logs are fully decoupled from the chat UI. `logging_config.py` writes structured JSON to `logs/agent.log` (one record per line) while the terminal shows only Rich-rendered output. Key fields emitted per node: `node`, `intent`, `golden_matches`, `sql_len`, `retry_count`, `row_count`, `redaction_count`, `error_type`. Log level is controlled by the `LOG_LEVEL` env var.

In production: LangSmith provides full graph traces per invocation (node inputs, outputs, LLM prompts, latency). A Cloud Logging → BigQuery sink makes log data queryable with SQL. Cloud Monitoring alerts on `error_rate > 5%` and `sql_retry_count_p95 > 1`.

---

#### Persona Management

The agent's communication style is driven by the `AGENT_PERSONA` env var. The default is brief and data-focused; operators can override it without touching code. In Cloud Run this means Edit & Deploy New Revision → update the env var — seconds, not a pipeline run.

In production, a Firestore document read per-invocation would let the persona be updated live without any redeployment. Persona versions would be timestamped for rollback.

---

#### Extending the Agent

The LangGraph state machine is designed for extension. Adding a new capability is usually three steps:

**New intent** (e.g. "send report by email"): add the label to `INTENT_CLASSIFICATION_PROMPT`, write a node in `nodes.py`, register it in `graph.py`.

**New data source** (e.g. inventory DB): add a client module, add its schema to `agent/schema.py` — the SQL generator and validator pick it up automatically.

**New output format** (e.g. charts): add a `generate_chart` node that operates on `state["query_result"]` and wire it after `mask_pii`.

No changes to the overall state machine structure are needed for most extensions.

---

### 2.3 Error Handling Summary

| Scenario | Behaviour |
|---|---|
| Hallucinated table name | Pre-flight validator catches it; returned as correction error — no BigQuery call |
| Hallucinated column name | Pre-flight column validator catches it; returned as correction error |
| SQL syntax error | Self-correction loop, up to 3 attempts; correction prompt includes full live schema |
| Query returns 0 rows | Immediate friendly message, no retry |
| Auth / IAM / quota error | Tagged `FATAL:`, routed to error response — never retried |
| BigQuery API timeout | `google-cloud-bigquery` retries; after 3rd failure → error response |
| Gemini rate limit (429) | Exponential back-off by `langchain-google-genai` |
| Embedding call fails | `retrieve_similar()` returns `[]`; SQL generation continues without few-shot examples |
| Schema fetch fails at startup | Falls back to hardcoded schema |
| Knowledge store write fails | Logged, silently skipped; report still shown |
| Unknown intent | Falls through to `general` → direct LLM response (no SQL, no BigQuery) |
| Unhandled exception | Caught in `main.py`, friendly message shown, CLI loop continues |

---

## 3. Setup Instructions

### Prerequisites

- Docker + Docker Compose
- A GCP project with BigQuery enabled ([free tier: 1 TB/month](https://cloud.google.com/bigquery/pricing))
- A GCP service account JSON key with BigQuery read access
- **Gemini:** a free API key from [Google AI Studio](https://aistudio.google.com/app/apikey)
- **Ollama (optional):** a running Ollama instance with `llama3.2` (chat) and `nomic-embed-text` (embeddings) pulled

### Step 1 — Configure .env

```bash
cp .env.example .env
```

**Using Gemini (default):**
```ini
LLM_PROVIDER=gemini
GOOGLE_API_KEY=<your key>
GCP_PROJECT_ID=<your project>
DATABASE_URL=postgresql://opsfleet:opsfleet_secret@postgres:5432/opsfleet
```

**Using Ollama (fully local, no API key):**
```ini
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://host.docker.internal:11434   # Mac / Windows Docker Desktop
OLLAMA_MODEL=llama3.2
OLLAMA_EMBED_MODEL=nomic-embed-text
GCP_PROJECT_ID=<your project>
DATABASE_URL=postgresql://opsfleet:opsfleet_secret@postgres:5432/opsfleet
```

### Step 2 — BigQuery credentials

Place your service account key file in the project root. Set in `docker-compose.yml`:
```yaml
GOOGLE_APPLICATION_CREDENTIALS: /app/<your-key-file>.json
```

### Step 3 — First run

```bash
docker compose run --rm app
```

Docker Compose starts PostgreSQL (pgvector edition), waits for it to be healthy, then launches the CLI. The image is built automatically on the first run. All tables (reports, manager_memory, golden_knowledge) are created on first connection.

### Step 4 — Seed the Golden Knowledge base

In a separate terminal, run once after Step 3:
```bash
docker compose run --rm --no-deps app python scripts/seed_knowledge.py
```

This embeds 12 expert-crafted trios and stores them in PostgreSQL. The agent will now retrieve relevant SQL examples for similar questions from the very first manager query.

### After a code change

```bash
docker compose build app && docker compose run --rm app
```

### Stop everything

```bash
docker compose down        # stop containers, keep postgres data
docker compose down -v     # stop and wipe all data (fresh start)
```

### Running without Docker (local dev)

```bash
pip install -r requirements.txt
docker compose up -d postgres
gcloud auth application-default login
python main.py
python scripts/seed_knowledge.py   # seed knowledge base
```

---

## 4. Running Tests

```bash
docker compose run --rm app python -m pytest tests/ -v
```

| Test file | What it covers | Needs live services |
|---|---|---|
| `tests/test_pii.py` | Column-name + regex PII masking | No |
| `tests/test_routing.py` | Intent routing, SQL table/column validation, retry + fatal routing | No |
| `tests/test_store.py` | Reports CRUD, search, user isolation, uuid casting | PostgreSQL |
| `tests/test_memory.py` | Directive append atomicity, history trim, learned context, compile | PostgreSQL |
| `tests/test_evaluation.py` | LLM-as-judge end-to-end eval | BigQuery + LLM (`EVAL_TESTS=1`) |

Fast tests only (no LLM, no BigQuery):
```bash
docker compose run --rm app python -m pytest tests/ -v -k "not evaluation"
```

Live evaluation suite:
```bash
docker compose run --rm app python -m pytest tests/test_evaluation.py -v -s
```

---

## 5. Example Session

```
Your name: alice

Hello, alice! Logs → logs/agent.log.

── First session ───────────────────────────────────────────────────

You: What are the top 5 products by revenue?

╭── Assistant ───────────────────────────────────────────────────────╮
│ ## Top 5 Products by Revenue                                       │
│                                                                    │
│ *Key finding:* Outerwear dominates — ThermoFlex Pro at $2.1M.     │
│                                                                    │
│ | Rank | Product               | Revenue    |                      │
│ |------|-----------------------|------------|                      │
│ | 1    | ThermoFlex Pro Jacket | $2,104,320 |                      │
│ | 2    | AllTerrain Running    | $1,876,540 |                      │
│ | 3    | Summit 60L Backpack   | $1,654,210 |                      │
│                                                                    │
│ *Recommendations:* Stock up on ThermoFlex pre-winter.             │
╰────────────────────────────────────────────────────────────────────╯

You: Remember to always include year-over-year comparisons

╭── Assistant ───────────────────────────────────────────────────────╮
│ Got it — I'll always include year-over-year comparisons.           │
╰────────────────────────────────────────────────────────────────────╯

── Second session (next day) ────────────────────────────────────────

Your name: alice

Welcome back, alice! I remember your preferences.

You: Show top products by revenue

╭── Assistant ───────────────────────────────────────────────────────╮
│ ## Top Products — Revenue with YoY Growth                          │
│                                                                    │
│ | Product               | 2024 Rev   | 2023 Rev   | YoY Δ  |      │
│ |---|---|---|---|                                                   │
│ | ThermoFlex Pro Jacket | $2,104,320 | $1,780,100 | +18.2% |      │
│ | AllTerrain Running    | $1,876,540 | $1,683,210 | +11.5% |      │
│                                                                    │
│ *(Directive applied: year-over-year comparisons)*                  │
╰────────────────────────────────────────────────────────────────────╯

You: Delete my reports from today

╭── Assistant ───────────────────────────────────────────────────────╮
│ I found **2 reports** matching your request:                       │
│   • [2026-06-28] Top 5 products by revenue                         │
│   • [2026-06-28] Top products — Revenue with YoY Growth            │
│                                                                    │
│ This action is **irreversible**. Type **yes** to confirm.          │
╰────────────────────────────────────────────────────────────────────╯

You: yes

╭── Assistant ───────────────────────────────────────────────────────╮
│ Deleted **2** report(s) successfully.                              │
╰────────────────────────────────────────────────────────────────────╯
```

---

## 6. Project Structure

```
opsfleet/
├── agent/
│   ├── __init__.py
│   ├── embeddings.py     # Embedding factory — Gemini text-embedding-004 or Ollama
│   ├── graph.py          # LangGraph state machine — nodes, edges, routing
│   ├── llm.py            # LLM provider factory (Gemini / Ollama, from env)
│   ├── nodes.py          # All node implementations + routing functions
│   ├── prompts.py        # Every LLM prompt, parameterised with placeholders
│   ├── schema.py         # Live BigQuery schema fetcher, cached per process
│   └── state.py          # AgentState TypedDict
├── reports/
│   ├── __init__.py
│   ├── knowledge.py      # GoldenKnowledgeStore — pgvector store + retrieve
│   ├── memory.py         # ManagerMemoryStore — directives, history, learned context
│   └── store.py          # Reports library — save, list, search, delete
├── scripts/
│   └── seed_knowledge.py # One-time seed of 12 expert trios into knowledge base
├── tests/
│   ├── conftest.py       # Shared fixtures
│   ├── test_evaluation.py # LLM-as-judge eval (EVAL_TESTS=1 to run)
│   ├── test_memory.py    # ManagerMemoryStore — directive atomicity, history, compile
│   ├── test_pii.py       # PII masking — column blocklist + regex
│   ├── test_routing.py   # Intent routing, SQL validation, retry + fatal routing
│   └── test_store.py     # Reports store — CRUD, search, UUID casting, user isolation
├── bq_client.py          # BigQuery client wrapper (provided)
├── conftest.py           # Root conftest — DATABASE_URL env override for tests
├── docker-compose.yml    # pgvector PostgreSQL + app services
├── Dockerfile
├── logging_config.py     # Structured JSON file logging, decoupled from CLI output
├── main.py               # CLI entry point — session loop, memory wiring
├── requirements.txt
├── .env.example
└── README.md
```

**Key design decisions:**
- `agent/` nodes are stateless — they only read from and write to `AgentState`; all I/O is in `reports/`
- All LLM prompts live in `prompts.py` — changing tone, format, or schema context requires editing one file
- Embedding and LLM providers are selected by the same `LLM_PROVIDER` env var — no split configuration
- PostgreSQL serves three purposes (reports, memory, knowledge) — zero extra infra for the prototype
- `main.py` owns the session lifecycle: load memory → restore history → run graph → persist history → learn preferences

---

## 7. Prototype vs. Production Gap

| Feature | Prototype | Production path |
|---|---|---|
| Golden Knowledge retrieval | PostgreSQL + pgvector, cosine search | Vertex AI Vector Search; 10M+ vectors, sub-10ms retrieval |
| Knowledge curation | All successful trios auto-stored | Human review queue → approval gate → batch embed + upsert |
| Embedding model | Gemini `text-embedding-004` / Ollama `nomic-embed-text` | Same; or a fine-tuned domain embedding model |
| Manager memory | PostgreSQL JSONB | Same schema; Cloud SQL managed, or Firestore for sub-5ms reads |
| Persona management | `AGENT_PERSONA` env var + container restart | Firestore document; loaded per-invocation; CEO-editable |
| Auth | ADC service account JSON file | Workload Identity Federation (no key files in containers) |
| Multi-user sessions | Sequential CLI | FastAPI + LangGraph thread checkpoints; `interrupt_before` for confirmation flows |
| Observability | Structured JSON file logs | Cloud Logging sink → BigQuery; LangSmith for trace-level debugging |
| Scalability | Single container | Cloud Run autoscaling; BigQuery connection pooling |
