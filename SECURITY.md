# Security

Do not commit API keys, `.env` files, SSH identities, access tokens, private
endpoints, or unredacted session traces.

Before every push, run:

```bash
cd text_classification
python audit_release.py
```

The provided experiment scripts read `ANTHROPIC_API_KEY` from the process
environment. The repository intentionally contains no credential loader and no
committed key value.
