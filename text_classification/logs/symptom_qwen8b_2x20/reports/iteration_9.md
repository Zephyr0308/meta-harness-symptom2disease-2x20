# Iteration 9 report

Dataset: Symptom2Disease (22-class). Frontier entering iter9: pairwise_runoff_commit /
retrieval_reliability_router 90.0% (TF-IDF k-NN k=8 -> reliability gate routes demos vs
demo-free + snap/corroboration commit; runoff on contested cases added +0).

## What changed
- `coverage_anchored_tail` (exploit): on the low-signal (no-demo) tail, replace the demo-free
  prompt with an UNBIASED class-balanced coverage panel (one intra-class medoid per learned
  class) through the byte-identical commit prompt. Reliable path untouched.
- `coverage_arbitrated_commit` (explore): on contested on-manifold answers (rival R with
  support >= A, >=2), take a second opinion from a STRUCTURALLY INDEPENDENT coverage panel
  (one medoid/class) and flip A->R only if that view independently lands on exactly R.

## Results
- coverage_anchored_tail: **86.0%** (-4.0).
- coverage_arbitrated_commit: **86.0%** (-4.0).

## Why
- Tail coverage panel regressed: on the low-signal tail the model's pure-knowledge answer beats
  any grounding; injecting 22 medoids reintroduces exactly the kind of misleading reference set
  that routing removed in iter7. Adding evidence to the tail is net-harmful.
- Independent coverage arbiter regressed: the medoid panel is a WEAKER evidence structure than
  the local neighbourhood, so its "independent confirmation" flips some correct A->R.

## Takeaway
- Both fresh mechanisms (coverage grounding, coverage arbitration) confirm: adding OR re-deriving
  evidence never beats the reliable-path first answer, and the tail wants LESS not more.
- The frontier is plateaued at 90% across iters 7-9; every "add/override/re-ask" lever is spent.
- Next: attack retrieval QUALITY AT THE SOURCE using the LABEL signal (never tried) - purer stores
  and discriminative features - rather than more query-time arbitration.
