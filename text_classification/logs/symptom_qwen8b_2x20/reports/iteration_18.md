# Iteration 18 report

Dataset: Symptom2Disease (22-class, 50 val). Frontier entering iter18: reasoning_recovery_commit
96.0% (48/50) = router + word-TFIDF k-NN demos + profile/off-manifold/NB content gates +
reasoning recovery. Val saturated; 2 residual errors are label-noise (fever/lymph-node case
gold-labelled "chicken pox" with no rash; a query literally saying "I have asthma" gold-labelled
"allergy") - unreachable by any general system.

## What changed
- `global_content_fallback` (exploit): replace the degraded-branch (off-manifold veto, hedge,
  unusable) retrieval-only choices with a GLOBAL all-class Bernoulli-NB content oracle - keep a
  confident answer if content top-3, content-best veto/fallback TARGET, content unusable-tail fallback.
- `calibrated_content_override` (explore): a GLOBAL one-vs-rest log-odds classifier that OVERRIDES
  the model's confident on-manifold answer only in its calibrated ~1.0-precision regime
  (norm-margin>=0.12 AND winning class retrieval-supported), running LAST after every proven gate.

## Results
- global_content_fallback: **94.0% (-2.0)**. Changing degraded-branch TARGETS is not inert on val:
  the unusable/veto branches DO fire (e.g. the nearest-plurality fallback), and swapping in a
  content-best target broke a previously-correct case.
- calibrated_content_override: **96.0% (+0.0)** (tie). The calibrated override regime is conservative;
  it fires ~0 net on val's clean, on-manifold generations - a pure test-set generaliser.

## Why / Takeaway
- 7th straight iteration at 96%. Confirmed asymmetry sharpens: (a) CALIBRATION can license overriding
  the model at zero val cost (tie), but (b) replacing the heuristics on EXISTING degraded branches
  regresses because those branches are NOT empty on val. Safe recipe stays: byte-identical generation,
  KEEP-ONLY additions or NEW disjoint gates; never re-target the degraded branches that already fire.
