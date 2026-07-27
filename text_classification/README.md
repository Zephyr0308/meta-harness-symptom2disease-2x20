# Meta-Harness: Symptom2Disease 2x20 Experiment

This repository is a focused, sanitized artifact for one Meta-Harness search on
the Symptom2Disease text-classification task.

- Base model: `Qwen/Qwen3-8B`, served through an OpenAI-compatible endpoint
- Proposer: Claude CLI, configured through `ANTHROPIC_API_KEY`
- Mode: offline
- Search budget: 20 iterations, 2 candidates per iteration
- Train/validation/test sizes: 200 / 50 / 212
- Seed: 42
- Best discovered system: `reciprocal_nn_commit`

The outer loop lets the proposer inspect source code, prior candidate summaries,
frontier results, and execution traces. It writes new memory-system
implementations into `agents/`; the unchanged inner loop then evaluates each
candidate on the validation split.

## Results

The search produced exactly 40 unique candidates. The selected system achieved:

| Split | Accuracy | Correct | Context |
|---|---:|---:|---:|
| Validation | 96.0% | 48 / 50 | 6,030 chars |
| Formal test | 86.3% | 183 / 212 | 6,587 chars |

The formal test artifact is
`results/Symptom2Disease/reciprocal_nn_commit/qwen3-8b/test.json`.
The separate `results_s2d_compare512/` directory contains the no-context and
few-shot comparison run.

## Repository Contents

```text
agents/                         baselines, 40 candidates, and final system
data/symptom_diagnosis/         fixed train/validation/test data
logs/symptom_qwen8b_2x20/       validation logs, frontier, reports, Claude traces
results/                        formal final test
results_s2d_compare512/         no-context and N=4/16/64 comparisons
figures/                        iteration, Pareto, context, and summary figures
.claude/skills/meta-harness/    proposer instructions used in the search
```

`claude_sessions/` preserves both successful sessions and retries caused by
connectivity or runtime failures. Local paths, remote hosts, and credentials are
redacted in this public artifact.

## Environment

Install dependencies from this directory:

```bash
uv sync
```

Copy `.env.example` to `.env` only for local use. Never commit `.env`.
Set the Claude key in the current shell:

```powershell
$env:ANTHROPIC_API_KEY = "<your-key>"
```

Expose Qwen through the local endpoint in `config.yaml`. For an AutoDL host, the
included tunnel helper accepts the host and identity file as command-line
parameters and does not store either value:

```powershell
.\start_autodl_tunnel.ps1 -HostName "<remote-host>" -IdentityFile "<key-path>"
```

Run the original 20-iteration experiment:

```powershell
.\run_s2d_evolve_20.ps1
```

Equivalent direct command:

```bash
PYTHONPATH=.. uv run python meta_harness.py \
  --iterations 20 \
  --model Qwen/Qwen3-8B \
  --run-name symptom_qwen8b_2x20 \
  --fresh
```

The experiment invokes external model services and is not run by CI.

## Offline Verification

The release audit does not call an LLM:

```bash
uv run python audit_release.py
```

It verifies the 20x2 candidate manifest, candidate source files, final metrics,
file-size limits, and common secret/private-path patterns.

## Provenance

This artifact is derived from
[`stanford-iris-lab/meta-harness`](https://github.com/stanford-iris-lab/meta-harness).
The Symptom2Disease data was vendored by the upstream project from
[`metaevo-ai/mce-artifact`](https://github.com/metaevo-ai/mce-artifact).
Both upstream repositories are MIT licensed. See `THIRD_PARTY.md`.

The dataset and results are for research reproduction, not clinical use.
