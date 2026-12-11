# `config/`

Sanitized JSON configuration templates copied into place before running indexing or serving. Real operational configs (`scope.json`, `canonical_records.json`) are excluded by `.gitignore`.

| Template | Target | Purpose |
|---|---|---|
| `scope.example.json` | `scope.json` | Google Drive folder IDs to include/exclude, `content` vs `listing` modes, and folder splitting rules (`labrag/scope.py`) |
| `canonical_records.example.json` | `canonical_records.json` | Rule-based canonical intent definitions (`records` dictionary) for high-priority file/subfolder lookups (`labrag/catalog.py`) |
