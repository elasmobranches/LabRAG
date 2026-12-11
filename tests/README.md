# `tests/`

Offline `unittest` suite (16 test modules, 232 test methods) requiring zero external API, Qdrant, or LLM connections.

## Running tests

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Coverage

| Area | Modules |
|---|---|
| **Routing & Intent** | `test_router.py`, `test_server_routing.py`, `test_intent.py`, `test_messages.py` |
| **Slack Pipeline** | `test_slack_channels.py`, `test_slack_recency.py` |
| **Hybrid Drive Location** | `test_drive_live.py`, `test_rclone_auth.py`, `test_ancestry.py`, `test_location_hybrid.py`, `test_location_merge.py` |
| **Web Search & Refresh** | `test_web_search.py`, `test_weekly_refresh.py` |
| **Public Repo Hygiene** | `test_public_audit.py`, `test_public_config.py`, `test_public_deploy.py` |
