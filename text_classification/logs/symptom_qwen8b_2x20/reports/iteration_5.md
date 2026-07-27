# Iteration 5 report

Dataset: Symptom2Disease (22-class). Frontier entering iter5: guarded_commit_retrieval
84.0% (word TF-IDF k-NN, k=8, flat nearest-first full-text demos + guarded output
layer). Iter4 predicted retrieval SCORING was the next lever (LOO label acc 0.70->0.76).

## What changed
- `bm25_commit_retrieval` (exploit, retrieval scoring): rank by Okapi BM25
  (k1=1.5,b=0.75) over the boilerplate-stripped payload; full-text demos + guarded
  output kept byte-identical. LOO recall@8 0.89->0.905.
- `subword_ngram_retrieval` (explore, retrieval scoring): char 3-5-gram TF-IDF over
  the stripped payload (best measured LOO ranker: top-1 0.765, recall@8 0.915).

## Results
- bm25_commit_retrieval: **76.0%** (-8 vs frontier).
- subword_ngram_retrieval: **80.0%** (-4 vs frontier).

## Why
- Both REGRESSED despite better offline LOO retrieval metrics. Offline
  nearest-neighbour label accuracy / recall@8 does NOT predict val accuracy: the
  model exploits the dense same-class evidence the word-TF-IDF neighbourhood gives
  it, and BM25/char-ngram reshuffle that neighbourhood in ways that break the
  winning frontier behaviour on the noisy 50-example val set.

## Takeaway
- Retrieval SCORING is now a confirmed dead end (BM25, char-ngram, MMR,
  boilerplate-strip all tie or regress). Do NOT trust offline LOO recall as a proxy.
  The only productive lever remains the OUTPUT/DECISION layer (guarded's +2). Next:
  mine the frontier's actual val generations for the residual error structure and
  target the decision layer, not retrieval.
