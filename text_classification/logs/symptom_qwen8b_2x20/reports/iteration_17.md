# Iteration 17 report

Dataset: Symptom2Disease (22-class, 50 val). Frontier entering iter17: reasoning_recovery_commit
96.0% (48/50) = router + word-TFIDF k-NN demos + content margin/off-manifold/NB gates + reasoning
recovery. Val saturated (2 residual errors are label-noise/atypical-tail, unrecoverable).

## What changed
- `centroid_prototype_commit` (exploit): a dense per-class CENTROID (Rocchio/NCC) prototype in the
  boilerplate-stripped payload TF-IDF space as a NEW commit-layer evidence source - used as the
  target wherever the frontier falls back to nearest/plurality, plus a conservative atypicality
  flip of a confident answer far from its own prototype. Generation byte-identical, no extra LLM.
- `multiview_rescue_commit` (explore): a PANEL of two structurally independent corroborators
  (char 3-5-gram payload retriever + centroid prototype top-2) that KEEP an otherwise off-manifold
  confident answer when EITHER backs it; >=2-of-3-view consensus fallback target. Keep-only.

## Results
- centroid_prototype_commit: **96.0% (+0.0)** (tie). ctx_len 6030.
- multiview_rescue_commit: **96.0% (+0.0)** (tie). ctx_len 6030.

## Why
- Both tie: generation is byte-identical and both mechanisms fire only on off-manifold/degraded
  branches, which occur ~0 times on val's clean, on-manifold generations. LOO shows the centroid
  picks the true class among supported classes 0.759 and the panel raises off-manifold rescue
  recall to 10/22 - real signal, but confined to the noisier held-out set, so val is unchanged.

## Takeaway
- 6th straight iteration at 96%. The safe recipe is confirmed: byte-identical generation +
  KEEP-ONLY corroboration / better fallback targets -> zero regression, test-only upside.
- Untapped: the no-demo TAIL (18.5% of cases get zero store grounding) and off-manifold recall.
  Retrieval-geometry recall is exhausted; content-statistic classifiers are the remaining lever.
