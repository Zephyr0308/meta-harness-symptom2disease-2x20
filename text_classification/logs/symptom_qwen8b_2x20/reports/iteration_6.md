# Iteration 6 report

Dataset: Symptom2Disease (22-class). Frontier entering iter6: guarded_commit_retrieval
84.0% (TF-IDF k-NN, k=8, flat nearest-first full-text demos + guarded output layer).

## What changed
- `corroboration_gated_commit` (exploit, output-arbitration): on top of guarded commit,
  add a corroboration gate - keep the model's single-label answer only if it appears
  among the k retrieved neighbours; an "off-manifold" answer (zero neighbourhood support)
  defers to the nearest precedent. Corroborated minority answers are kept.
- `consensus_primed_commit` (explore, prompt-architecture): inject an explicit tally of
  neighbour labels + a confusable-tie callout as decision support to weigh.

## Results
- corroboration_gated_commit: **86.0%** (+2) -> NEW FRONTIER (43/50, ctx 7286).
- consensus_primed_commit: **80.0%** (-6).

## Why
- Corroboration gate recovered off-manifold answers at no risk to corroborated ones
  (offline: every correct answer is corroborated), so it can only gain: +1 example.
- Consensus priming regressed: surfacing the tally pulls the model toward retrieval
  consensus, but the model BEATS plurality on disagreements, so the prior is net-harmful;
  the summary also adds prompt noise. Second confirmation that consensus/voting is a dead end.

## Takeaway
- Output-arbitration headroom is essentially exhausted (corroboration was the last safe
  off-manifold fix). Do NOT surface consensus/plurality. Cache-reconstruction of the 7
  residual errors: 3 are recall failures where retrieval MISLEADS the model (true class
  absent, demos drag it wrong), 4 are noisy confusable pairs. Next lever: conditional
  memory USE - drop demonstrations when retrieval is unreliable - not more arbitration.
