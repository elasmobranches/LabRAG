# `deploy/`

Portable `systemd` service and timer templates for running the LabRAG FastAPI backend and automated weekly incremental refresh.

| File | Role |
|---|---|
| `labrag-server.service.example` | Long-running `uvicorn labrag.server:app` service on port 8100 with `.env` loading and `on-failure` restart |
| `labrag-weekly-refresh.service.example` | One-shot `flock`-guarded execution of `scripts/weekly_refresh.py` |
| `labrag-weekly-refresh.timer.example` | Weekly schedule (`Mon 04:00` local time, `Persistent=true`) |

Update the Python interpreter path, working directory, and bind address before installing into `/etc/systemd/system/` or `~/.config/systemd/user/`.
