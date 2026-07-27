# Iteration 4 report

Dataset: Symptom2Disease (22-class). Frontier entering iter4: similarity_retrieval
82.0% (word TF-IDF cosine k-NN, k=8, flat nearest-first, full-text demos).

## What changed
- `guarded_commit_retrieval` (exploit, output-arbitration): retrieval + prompt kept
  byte-identical to the frontier; added a post-generation commitment layer - snap the
  answer to the learned label set; hedge -> nearest label in retrieval; runaway/empty
  -> nearest-first neighbour plurality. Never overrides a valid single-label answer.
- `dense_symptom_retrieval` (explore, representation): detect shared boilerplate as
  the longest common prefix/suffix and strip it from BOTH the retrieval vectors AND
  the demonstrations; flat nearest-first.

## Results
- guarded_commit_retrieval: **84.0%** (+2) -> NEW FRONTIER (42/50, ctx 7286).
- dense_symptom_retrieval: **80.0%** (-2 vs frontier; ctx 1882).

## Why
- Guarded recovered unusable generations (truncated <think>, hedges, off-vocab) at no
  risk to valid answers, so it can only gain - but the gain is one example (42 vs 41).
- Dense regressed: stripping boilerplate from the DEMONSTRATIONS broke the winning
  full-text nearest-first format the model exploits; the (genuine) retrieval-vector
  gain from payload isolation was outweighed by the demo change. Big ctx savings only.

## Takeaway
- Output headroom is now small (LOO: model beats neighbour plurality 12-4 on
  disagreements). Representation is the live lever: strip boilerplate for VECTORS
  ONLY, keep full-text demos. Retrieval SCORING is untried - LOO nearest-neighbour
  label acc 0.70->0.76 (BM25 / subword char n-grams over payloads). Target next.
