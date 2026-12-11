# `scripts/`

Operational CLI scripts for Drive/Slack discovery, indexing, weekly incremental refresh, and live routing checks.

| Script | Role |
|---|---|
| `scan_drive.py`, `scan_scope.py` | Discover Google Drive folder trees and audit configured scope coverage |
| `index.py` | Index Google Drive documents into Qdrant (supports `--stats`, `--drop-root`, `--retry-failed`) |
| `index_slack.py` | Collect Slack messages (full or `--incremental`) and index thread chunks into `lab_slack` |
| `build_slack_context.py` | Generate LLM thread summaries (`thread_context_combined.jsonl`) with resume support |
| `index_slack_parent.py` | Index thread-level parent vectors into `lab_slack_parent` |
| `weekly_refresh.py` | Run the 7-stage non-destructive weekly refresh pipeline (`--check` runs read-only `preflight` + `verify` steps) |
| `check_routing.py` | Live regression check against `/search` for routing and channel resolution |
