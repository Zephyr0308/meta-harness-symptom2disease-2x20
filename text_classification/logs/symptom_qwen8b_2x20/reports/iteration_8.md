# Iteration 8 report

Dataset: Symptom2Disease (22-class). Frontier entering iter8: retrieval_reliability_router
90.0% (TF-IDF k-NN k=8 -> reliability gate routes demos vs demo-free + snap/corroboration commit).

## What changed
- `pairwise_runoff_commit` (exploit, evidence-concentration): when retrieval CONTESTS the
  model's on-manifold answer A (rival R with >= neighbourhood support, rsup>=2), re-ask the
  SAME commit prompt over only the nearest exemplars of A and R (focused binary runoff),
  accepting only A or R. Prompt byte-identical; no-demo tail untouched.
- `self_verification_commit` (explore, chain-of-verification): on the same contest trigger,
  ask the model to audit A (state hallmarks, check fit, name a better option); accept a
  correction only if corroborated by the k neighbours.

## Results
- pairwise_runoff_commit: **90.0%** (+0) — tied frontier; recorded as best_system on tiebreak.
- self_verification_commit: **88.0%** (-2).

## Why
- Runoff fired on contested cases but netted zero: on this val the first-pass answer is already
  as good as a focused second look, so the 0.72->0.85 top-2 headroom didn't convert.
- Self-verification regressed: introspective re-asking flips some correct answers; the model's
  self-audit is not a better signal than its first pass even behind a corroboration guard.

## Takeaway
- Re-asking the SAME model over the SAME neighbourhood on contested cases is neutral-to-negative
  (pairwise tie, self-verify -2). The reliable-path first answer is hard to beat.
- Next: stop re-querying the reliable neighbourhood. Attack the low-signal tail (fertile), or
  bring an INDEPENDENT evidence structure (e.g. unbiased class-coverage grounding) rather than
  concentrating/re-asking the same local cases.
