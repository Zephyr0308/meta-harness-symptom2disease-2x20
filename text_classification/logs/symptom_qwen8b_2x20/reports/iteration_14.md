# Iteration 14 report

Dataset: Symptom2Disease (22-class). Frontier entering iter14: content_offmanifold_commit /
content_posterior_commit at 96.0% (48/50). Both remaining val errors are label-noise/tail.

## What changed
- `reasoning_corroborated_commit` (exploit): guard every deterministic content-flip so it fires
  only toward a class NAMED in the model's own reasoning trace OR the strict neighbourhood
  plurality (suppress store-only spurious flips); add a reasoning-triggered off-manifold flip to
  a model-considered, supported rival. First use of the reasoning field. No extra LLM calls.
- `reasoning_recovery_commit` (explore): use the reasoning trace as a RECOVERY oracle on the
  degraded-generation branches only (unusable answer -> most-supported named label; hedge ->
  named candidate; off-manifold -> keep if reasoning names it uniquely). Confident path untouched.

## Results
- reasoning_corroborated_commit: **96.0%** (tie, +0). ctx_len 6030.
- reasoning_recovery_commit: **96.0%** (tie, +0). ctx_len 6030. Became frontier tiebreak holder.

## Why
- Both tie: val generations are clean/on-manifold, so the recovery branches (unusable/hedge/
  off-manifold) fire ~0 times on val; the 2 residual errors are unrecoverable (true class ranks
  ~7th by every signal; a mislabeled "asthma"->allergy tail case). Mechanisms are test-set
  generalisers, val-inert by construction.

## Takeaway
- Val fully SATURATED at 96% across 6 systems; commit-layer + reasoning-trace mining is EXHAUSTED
  on val (3 straight iterations of ties). Per anti-axis rule, STOP adding content/commit gates.
- Untapped TEST levers: retrieval RECALL (base word-TFIDF recall@8~0.89; discriminative rankers
  hit 0.95 LOO but each single view regressed val ~-2..-6) and the no-demo tail. Next: switch to
  robust SELECTION, holding generation byte-identical where reliable so val stays 96, test rises.
