# Iteration 13 report

Dataset: Symptom2Disease (22-class). Frontier entering iter13: content_offmanifold_commit
96.0% (router + pairwise log-odds margin-flip + content off-manifold veto). ~2 val errors left.

## What changed
- `content_posterior_commit` (exploit): HOLISTIC Bernoulli Naive-Bayes content posterior.
  Prior content gates are pairwise/sparse; this scores every supported class by the full
  content-token log-likelihood, flipping on-manifold A->R only when support(R)>=support(A) and
  R clears an absolute + per-token margin. Additive AFTER the pairwise gate.
- `agreement_gated_arbitration` (explore): a 2nd independent demo-free LLM generation; commit
  on agreement, else keep demo answer unless the knowledge answer is retrieval+content-favoured.

## Results
- content_posterior_commit: **96.0%** (ties frontier, +0).
- agreement_gated_arbitration: **96.0%** (ties frontier, +0).

## Why
- Both tie: the 2 residual val errors are unrecoverable (case A: fever/headache/lymph-node with
  NO chicken-pox signal, true class ranks ~7th by every signal; case B: patient literally says
  "asthma" but gold label is allergy, on the no-demo tail). No general mechanism reaches them.
- Posterior gate fired 0 times on val (conservative margins) - it is a test-set generaliser of
  the pairwise gate, not a val mover. Agreement gate's extra LLM call bought nothing on val.

## Takeaway
- Val is SATURATED at 96% (48/50); both remaining errors are label-noise/tail. Optimise for
  zero-regression + TEST generalisation, not the 2 val errors.
- Deterministic content gates have hit diminishing returns. The untapped signal is the model's
  REASONING trace (its self-generated differential) - no system has used it. Next: mine it.
