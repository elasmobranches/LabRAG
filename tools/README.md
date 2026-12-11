# `tools/`

Pre-publication security and hygiene auditing utilities.

| File | Role |
|---|---|
| `public_audit.py` | Standard-library-only scanner that walks all non-`.git` files under the target directory for secret assignments, `client_secret_*.json` filenames, RFC1918 private IPs, and optional custom forbidden strings (`--forbidden-file`) without echoing matched secret values |

```bash
python tools/public_audit.py .
```
