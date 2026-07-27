# Iteration 19 report

Dataset: Symptom2Disease (22-class, 50 val). Frontier entering iter19: reasoning_recovery_commit
96.0% (48/50) = router + word-TFIDF k-NN demos + profile/off-manifold/NB content gates +
reasoning recovery. Val saturated: the 2 residual errors are label-noise (chicken-pox query
with no rash -> model says dengue; "I have asthma" query gold-labelled allergy) and are
unreachable by any general, non-overriding system.

## What changed
- `reciprocal_nn_commit` (exploit): off-manifold KEEP rescue via RECIPROCAL (mutual-NN)
  corroboration - keep a confident answer A when some stored A-case ranks the query inside
  its own top-m (hubness-robust). Keep-only on the empty off-manifold branch.
- `crossview_consensus_commit` (explore): keep a confident off-manifold answer only on the
  CONSENSUS (>=2 of 3) of char-ngram / class-centroid / reciprocal-NN views (precision-first
  vs the earlier union rule).

## Results
- reciprocal_nn_commit: **96.0% (+0.0)** (tie) - became frontier best_system on the tiebreak.
- crossview_consensus_commit: **96.0% (+0.0)** (tie).

## Why / Takeaway
- 8th straight iteration at 96%. Both rescues fire 0x on val (off-manifold branch is empty on
  clean generations), so they are pure held-out generalisers - val cannot distinguish them.
- The off-manifold rescue is now the active locus, but every corroborator tried is a noisy
  RETRIEVAL-GEOMETRY view (forward/reciprocal k-NN, char-ngram, centroid). A LOO audit shows
  these back ~3 wrong classes/case. Next: try a SUPERVISED (class-discriminative) arbiter,
  which should be far sharper than geometry; keep overriding the model off the table (unsafe).
