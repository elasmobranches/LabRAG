# LabRAG

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-OpenAI--Compatible-009688)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Store-DC244C)](https://qdrant.tech/)
[![Tests](https://img.shields.io/badge/Tests-232%20offline%20unittest-brightgreen)](tests/README.md)

**English** | [한국어](README.ko.md)

A production-oriented multi-source Retrieval-Augmented Generation (RAG) backend built to search research-lab **Google Drive** documents, **Slack** channel threads, and **web** sources through a single OpenAI-compatible API (`/v1/chat/completions`, `/search`, `/health`).

Rather than blindly retrieving for every prompt, LabRAG classifies query intent first, routes across five retrieval modes, grounds answers with direct source links, and runs automated weekly incremental indexing.

> **Public snapshot note:** This repository is a sanitized public snapshot of the production backend. Credentials, raw documents, channel names, user names, private network settings, and operational logs are excluded and audited by [`tools/public_audit.py`](tools/public_audit.py).

---

## Request Flow & 5-Way Router

```mermaid
flowchart LR
    U[User Query] --> I[Intent Parser]
    I --> R{5-Way Router}
    R -->|general| G[Direct LLM]
    R -->|rag| D[Drive + Slack Retrieval]
    R -->|web| W[Tavily Web Search]
    R -->|rag_web| H[Internal + Web Parallel]
    R -->|location| L[Hybrid File Location]
    D --> K[Merge & Qwen3 Rerank]
    H --> K
    K --> C{Evidence Gate}
    C --> A[Answer Generation]
    W --> A
    A --> S[Citations & Search Notes]
    L --> P[Direct Path Rendering, no LLM]
```

*(The rule-based router in [`labrag/router.py`](labrag/router.py) matches Korean query patterns; English translations are shown below, with Korean trigger examples in [`README.ko.md`](README.ko.md).)*

| Mode | Example Query (translated) | Behavior |
|---|---|---|
| `general` | "Suggest a beginner workout routine" | Answers directly via the LLM without internal retrieval. |
| `rag` | "Summarize last month's project meeting notes" | Retrieves grounded evidence from Qdrant Drive + Slack indexes. |
| `web` | "Search the web for recent smart-farm policy updates" | Queries external web search (Tavily) directly without Qwen3 reranking. |
| `rag_web` | "Compare our robot project with recent web industry trends" | Runs internal RAG and web search concurrently (`asyncio.gather`) and separates citations. |
| `location` | "Where is Conference_2026.pdf?" | Combines filename/path catalog lookup, file-level synopsis (`docsyn`) semantic search, and live Google Drive API search, rendering paths directly without LLM hallucination. |

In `auto` mode, [`labrag/router.py`](labrag/router.py) evaluates forced modes, Open WebUI helper tasks, file-location intent, explicit source hints, internal work terms, and recency/web signals, falling back to a lightweight internal probe for ambiguous queries.

---

## Key Engineering Highlights

- **OpenAI-compatible FastAPI proxy (`labrag/server.py`):** Integrates directly with Open WebUI while keeping routing, retrieval, citation formatting, and failure isolation inside the backend.
- **Measured reranking & deduplication decisions (`labrag/models.py`, `labrag/rag.py`):** Switched from raw `/v1/rerank` to Qwen3 prompt-formatted `/classify` scoring (raising relevant-pair score from `0.049` to `0.9994`), and disabled aggressive dedup by default based on paired McNemar evaluation (`p = 0.0312`).
- **Structure-aware multi-format ingestion (`labrag/parse.py`, `labrag/tabular.py`, `labrag/chunk.py`, `labrag/store.py`):** Parses PDF, Office (`.docx`/`.xlsx`/`.pptx`), Korean `.hwp`/`.hwpx`, and tabular files while preserving table row/column structure; also includes grouped Qdrant retrieval (`search_grouped`, off by default via `GROUPED_ENABLED = False` in `labrag/rag.py`).
- **Live Google Drive hybrid location (`labrag/location.py`, `labrag/drive_live.py`, `labrag/ancestry.py`):** Merges indexed catalog matches, file-level synopsis search, and live Drive API results by file ID with root-ancestry verification so unindexed new files are still discoverable.
- **Graceful degradation & observability:** Isolates failures across Qdrant, Tavily, Slack, and Drive Live; exposes `/health` startup states (`ConnectError` → `ReadError` → `ok`) and Tavily quota counters; redacts secrets at retrieval time for Slack hits (`_redact_slack_secrets` in `labrag/rag.py`) and in `RcloneOAuth` repr.
- **232 offline unit tests (`tests/`):** Covers routing, intent/date parsing, Slack channel normalization, Drive OAuth/ancestry/merge, web-search fallback, weekly refresh stages, and public-repo security audits with zero external API calls.

---

## Code Reading Order

| Step | File | Responsibility |
|---:|---|---|
| 1 | [`labrag/server.py`](labrag/server.py) | OpenAI-compatible API, request sanitization, routing, and response assembly |
| 2 | [`labrag/router.py`](labrag/router.py) | 5-way mode selection (`general`, `rag`, `web`, `rag_web`, `location`) |
| 3 | [`labrag/rag.py`](labrag/rag.py) | Multi-source candidate fusion, reranking, source balancing, and prompt construction |
| 4 | [`labrag/store.py`](labrag/store.py) | Qdrant queries, grouped search, and metadata-based recency/folder lookups |
| 5 | [`labrag/drive_live.py`](labrag/drive_live.py) | Live Google Drive API fallback for newly added unindexed files |
| 6 | [`labrag/slack.py`](labrag/slack.py) | Slack channel collection and thread-level chunking |
| 7 | [`labrag/refresh.py`](labrag/refresh.py) | 7-stage incremental weekly refresh orchestration and health checks |

See [`docs/architecture.md`](docs/architecture.md) *(in Korean)* for detailed component interactions and data flow.

---

## Configuration & Quick Start

Copy the sanitized example configs and populate your environment:

```bash
cp .env.example .env
cp config/scope.example.json config/scope.json
cp config/canonical_records.example.json config/canonical_records.json
```

Install dependencies and launch the API server (assumes embedding, reranker, and generation endpoints are running):

```bash
python -m pip install -r requirements.txt
python -m uvicorn labrag.server:app --host 127.0.0.1 --port 8100
```

Start Qdrant and Open WebUI with Docker Compose:

```bash
docker compose up -d qdrant openwebui
curl -s http://127.0.0.1:8100/health
```

*(Note: when Open WebUI runs inside Linux Docker via `host.docker.internal:8100`, bind `uvicorn` to the appropriate interface or bridge address rather than loopback-only.)*

---

## Indexing, Weekly Refresh & Tests

```bash
# Drive & Slack indexing
python scripts/index.py
python scripts/index_slack.py
python scripts/weekly_refresh.py --check

# Offline unit test suite (232 tests) & public security audit
python -m unittest discover -s tests -v
python tools/public_audit.py .
docker compose config
```

Portable `systemd` service and weekly timer templates are provided in [`deploy/`](deploy/README.md).

---

## Repository Structure

```text
.
├── labrag/             # Core Python package (API server, 5-way router, RAG, Drive/Slack ingestion, refresh)
├── scripts/            # CLI entry points for scanning, Drive/Slack indexing, weekly refresh, and routing checks
├── config/             # Sanitized JSON config templates (scope, canonical records)
├── deploy/             # Portable systemd service & weekly refresh timer templates
├── docs/               # Architecture deep dive (docs/architecture.md)
├── tests/              # 16 offline unittest modules (232 tests, no external API calls)
├── tools/              # Pre-publication secret & private-string audit script (public_audit.py)
├── docker-compose.yml  # Qdrant + Open WebUI local stack
└── requirements.txt    # Python dependencies
```

Every directory includes its own `README.md`.
