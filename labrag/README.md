# `labrag/`

Core Python package implementing the LabRAG backend, retrieval pipelines, ingestion, and refresh orchestration.

## Module Groups

| Group | Modules |
|---|---|
| **API & Config** | `server.py` (OpenAI-compatible FastAPI app), `config.py` (`pydantic-settings` + `.env`), `models.py` (embed/rerank client) |
| **Intent & Routing** | `intent.py`, `router.py` (5-way mode router), `slack_channels.py` |
| **Retrieval & Prompting** | `rag.py`, `store.py` (Qdrant), `catalog.py`, `docsynopsis.py`, `web_search.py` (Tavily) |
| **Hybrid File Location** | `location.py`, `location_merge.py`, `drive_live.py`, `ancestry.py`, `rclone_auth.py` |
| **Drive Ingestion** | `drive.py`, `scope.py`, `fetch.py`, `filetypes.py`, `parse.py`, `tabular.py`, `chunk.py`, `listing.py`, `manifest.py`, `index.py` |
| **Slack & Refresh** | `slack.py` (collection, secret redaction, thread chunking), `refresh.py` (7-stage incremental refresh) |
| **Experimental Pilots** | `chunkctx.py`, `contextual.py`, `latechunk.py` (archived pilot modules not wired into the default serving path) |
