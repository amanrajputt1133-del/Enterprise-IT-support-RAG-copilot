# Enterprise IT Support RAG Copilot

**Tech Stack:** Python, LangChain, LangGraph, ChromaDB, FastAPI, Docker

An enterprise-grade, knowledge-grounded IT Support Assistant that ingests internal troubleshooting guides and SOPs, runs **Hybrid Retrieval (ChromaDB dense cosine + BM25 RRF)** with metadata filtering, orchestrates **multi-turn query handling, guardrails, and conditional human escalation** via **LangGraph**, and exposes REST endpoints, observability KPIs, and an interactive IT Support Web Console through **FastAPI**.

## Enterprise Capabilities

- **Document Ingestion & PII Guardrails (`app/ingestion.py`, `app/guardrails.py`)**
  - Supports `.md`, `.txt`, `.pdf`, and `.json` SOPs and troubleshooting guides.
  - Parses YAML frontmatter (`doc_id`, `title`, `category`, `os`, `department`, `severity`), normalizes whitespace/control artifacts, redacts sensitive secrets/PII (AWS keys, API tokens, SSNs, credit cards, private keys), splits by Markdown hierarchy (`#`, `##`, `###`), and chunks with `RecursiveCharacterTextSplitter`.
- **Hybrid Retrieval with Metadata Filtering (`app/vectorstore.py`)**
  - Combines persistent ChromaDB dense cosine similarity with sparse BM25 exact-term matching (for error codes like `Error 412`, registry/AD attributes, and hostnames) using **Reciprocal Rank Fusion (RRF)**.
  - Applies explicit and inferred metadata filters (`category`, `os` with `os="all"` compatibility, `department`, `severity`), with automatic fallback to unfiltered search when strict filters yield insufficient matches.
- **LangChain + LangGraph Multi-Turn Orchestration (`app/graph.py`, `app/session_store.py`)**
  - `analyze_query`: Classifies category, OS, urgency, and immediate-escalation risk via LangChain LCEL.
  - `retrieve_context`: Queries ChromaDB via Hybrid RRF retrieval.
  - `evaluate_grounding`: Checks prompt-injection guardrails, relevance threshold (`MIN_RELEVANCE_SCORE`), multi-turn failed attempts (`MAX_FAILED_ATTEMPTS_BEFORE_ESCALATION`), and high-risk security/privileged access rules.
  - Conditional routing to `generate_response` (with inline `[Source: doc_id | section]` citations) or `escalate_to_human`.
- **Human Review Queue & Closed-Loop KB Learning (`app/escalation_store.py`, `app/main.py`)**
  - Unresolved or high-risk requests persist in SQLite (`storage/escalations.db`) with AI triage summaries and citations.
  - Tier-2/Tier-3 engineers review tickets via the Web UI or `/api/escalations/{ticket_id}/review` (protected by optional `X-API-Key` when `ADMIN_API_KEY` is configured) and can index verified resolutions back into ChromaDB.
- **Observability, Evaluation & Deployment**
  - Live `/api/metrics` endpoint & **Analytics & KPIs** UI tab tracking AI deflection rate, average latency, top relevance score, and category breakdown.
  - Automated RAG benchmark harness in `eval/run_eval.py` + `eval/eval_dataset.json`.
  - Ready-to-run `Dockerfile`, `docker-compose.yml`, and `.github/workflows/ci.yml`.

## Quick Start

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env

# Run tests & RAG evaluation benchmark
pytest -v
python eval/run_eval.py

# Start FastAPI server + Web UI
uvicorn app.main:app --reload --port 8000
```

Or run via Docker Compose:
```bash
docker compose up --build
```

- **IT Support Web Console:** `http://localhost:8000`
- **FastAPI Swagger Docs:** `http://localhost:8000/docs`

## Core API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service status, active providers, indexed chunks, pending escalations |
| `POST` | `/api/documents` | Ingest an SOP via JSON payload |
| `POST` | `/api/documents/upload` | Upload `.md`, `.txt`, `.pdf`, or `.json` with metadata |
| `POST` | `/api/documents/ingest-directory` | Sync all SOPs in `KNOWLEDGE_BASE_DIR` |
| `GET` | `/api/documents` | List indexed documents and chunk counts |
| `DELETE` | `/api/documents/{doc_id}` | Remove a document from ChromaDB (supports `X-API-Key`) |
| `POST` | `/api/query` | Run multi-turn LangGraph RAG & escalation workflow |
| `GET` | `/api/sessions/{session_id}` | Retrieve conversation history for a session |
| `POST` | `/api/escalations` | Manually escalate an unresolved session |
| `GET` | `/api/escalations` | List escalation tickets (`?status=pending_review`) |
| `POST` | `/api/escalations/{ticket_id}/review` | Submit human review & optionally index resolution to KB (supports `X-API-Key`) |
| `GET` | `/api/metrics` | Deflection rate, average latency, average relevance, category counts |
