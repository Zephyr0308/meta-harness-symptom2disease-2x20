# Iteration 11 report

Dataset: Symptom2Disease (22-class). Frontier entering iter11: retrieval_reliability_router /
pairwise_runoff_commit 90.0% (k-NN k=8 -> reliability gate routes demos vs demo-free + commit).
Iter10 established: retrieval-representation changes 0/6; bottleneck is label-vs-prior, not recall.

## What changed
- `symptom_profile_commit` (exploit): a CONTENT-based (not label-count) commit gate. After the
  router commits an on-manifold model answer A, mine per-class distinctive vocabulary from the
  store (symmetric doc-freq log-odds) and flip A->rival B iff B has neighbourhood support>=2 and
  the query contains >=2 more of B's distinctive terms than A's while matching <=1 of A's.
- `contrastive_pair_lessons` (explore): learn-time LLM distills one prose "Key distinction" note
  per store-mined confusable pair (LOO co-dominance); inject it into the reliable-path PROMPT.

## Results
- symptom_profile_commit: **94.0%** (new frontier, +4 over 90.0).
- contrastive_pair_lessons: **90.0%** (-4 vs the new frontier).

## Why
- The content gate fixed the exact residual error class geometric arbitration could not: two
  confusable-pair cases where the model applied a generic prior but the query's own words matched
  the rival's store-convention vocabulary. Deterministic, no extra predict-time LLM calls.
- The lessons regressed by perturbing the GENERATION: injecting prose into the prompt changed the
  model's answers on cases it previously got right. The distilled knowledge itself was not the
  problem - the prompt channel was.

## Takeaway
- Winning axis remains the deterministic, store-grounded commit/repair layer (guarded ->
  corroboration -> router -> content-flip), each a zero-regression targeted repair.
- Keep the model's generation byte-identical; apply learned knowledge in the COMMIT layer, never
  the prompt. Retrieval-representation and prompt-architecture changes keep losing.
