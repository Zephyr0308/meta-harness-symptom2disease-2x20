# Meta-Harness Symptom2Disease 2x20

A sanitized, reproducible artifact for a 20-iteration Meta-Harness search over
memory-system code on Symptom2Disease.

## Headline Result

- 20 iterations, 2 candidates per iteration
- 40 unique candidate memory systems
- Qwen3-8B base model, Claude proposer
- Offline learning, seed 42
- Best system: `reciprocal_nn_commit`
- Validation accuracy: 96.0% (48/50)
- Formal test accuracy: 86.3% (183/212)
- Formal test memory context: 6,587 characters

The complete implementation, experiment traces, results, and documentation are
in [`text_classification/`](text_classification/README.md).

## Quick Audit

```bash
cd text_classification
python audit_release.py
```

The audit is fully offline and checks candidate integrity, final metrics,
file-size limits, secrets, private paths, and remote host leakage.

## Run

Install `uv`, start an OpenAI-compatible Qwen3-8B endpoint at
`http://127.0.0.1:8000/v1`, and set `ANTHROPIC_API_KEY` only in your local shell.

```powershell
cd text_classification
uv sync
.\run_s2d_evolve_20.ps1
```

No API keys, SSH hosts, private paths, or credentials are included in this
repository.

## Attribution

Derived from
[`stanford-iris-lab/meta-harness`](https://github.com/stanford-iris-lab/meta-harness).
Dataset provenance is documented in
[`text_classification/THIRD_PARTY.md`](text_classification/THIRD_PARTY.md).

This repository is for research reproduction and is not intended for clinical
use.
