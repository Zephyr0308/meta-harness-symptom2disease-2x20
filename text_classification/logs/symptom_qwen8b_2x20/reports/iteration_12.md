# Iteration 12 report

Dataset: Symptom2Disease (22-class). Frontier entering iter12: symptom_profile_commit
94.0% (router + pairwise log-odds margin-flip content gate); ~3 val errors left.

## What changed
- `content_offmanifold_commit` (exploit): a CONTENT OFF-MANIFOLD VETO on top of the
  margin-flip. After the pairwise gate declines to move on-manifold answer A, defer
  A->supported rival R when A has ZERO of its A-vs-R distinctive terms in the query while
  R has >=1 and support(R)>=support(A). Content analogue of the retrieval off-manifold
  veto; deterministic, generation byte-identical.
- `distilled_keyword_commit` (explore): LLM distils structured keyword sets per store-mined
  confusable pair, applied in a deterministic commit gate (not the prompt).

## Results
- content_offmanifold_commit: **96.0%** (new frontier, +2 over 94.0).
- distilled_keyword_commit: **94.0%** (-2 vs new frontier; ties old frontier).

## Why
- The veto recovered the one clean reliable-path loss where the model's class had no
  lexical grounding while a comparably-supported rival did: 47->48/50, 0 breaks.
- distilled_keyword tied: the commit layer avoided the prompt-perturbation that sank
  contrastive_pair_lessons, but LLM keyword sets added nothing beyond the store's own
  log-odds (redundant), and one flip broke a case -> net -2.

## Takeaway
- The deterministic, store-grounded commit/repair stack keeps compounding
  (guarded->corroboration->router->margin-flip->off-manifold-veto), each near-zero-regression.
- LLM-distilled knowledge stays net-neutral even in the commit layer: the store's own
  doc-frequency log-odds already captures the signal. Keep generation byte-identical.
