# Iteration 7 report

Dataset: Symptom2Disease (22-class). Frontier entering iter7: corroboration_gated_commit
86.0% (TF-IDF k-NN, k=8, flat nearest-first full-text demos + snap/corroboration commit).

## What changed
- `retrieval_reliability_router` (exploit, conditional-memory-use): per-query gate on
  retrieval geometry - if the neighbourhood is BOTH flat (top label <=2/8) AND weakly
  matched (top cosine <0.62), DROP the demos and answer from the task + model knowledge
  (snap only, no corroboration); otherwise keep the frontier demo + commit path.
- `dual_hypothesis_reconciliation` (explore, prompt-architecture): one generation emits
  a case_hypothesis + knowledge_hypothesis and reconciles them (default to case), with
  the off-manifold veto removed so knowledge overrides survive.

## Results
- retrieval_reliability_router: **90.0%** (+4) -> NEW FRONTIER (45/50, ctx 6030).
- dual_hypothesis_reconciliation: **82.0%** (-8).

## Why
- Routing won big: on the low-signal tail the k demos are an unrelated scatter that
  drags the model toward whichever off-topic class is nearest; removing them lets the
  model use its (strong) domain knowledge. Noise REMOVAL, not more evidence, is the lever.
- Dual-hypothesis regressed hard: forcing a two-slot reconciliation is a prompt-arch
  change (model does worse off the plain commit prompt) AND dropping the veto let
  knowledge overrides go off-manifold. Third confirmation that prompt-architecture /
  source-reconciliation changes hurt this model.

## Takeaway
- The ONLY productive lever is the post-generation decision layer that PRESERVES the
  winning generation (snap -> corroborate -> route). Retrieval-scoring, prompt-arch and
  consensus/override changes have all regressed (model >> any retrieval statistic).
- Next: gate threshold retuning is banned parameter-tuning; push instead on WHAT the
  model is asked to decide (e.g. focused binary re-decisions) without altering the prompt.
