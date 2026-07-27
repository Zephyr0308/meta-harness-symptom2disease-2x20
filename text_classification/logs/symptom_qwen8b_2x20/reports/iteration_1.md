# Iteration 1 report

Dataset: Symptom2Disease — 22-class fine-grained text classification, ~9 examples/class,
balanced. Baselines: no_memory 60.0%, fewshot_all 76.0%.

## What changed
- `similarity_retrieval` (exploit, selection algo): per-query TF-IDF cosine k-NN
  demonstrations (k=8) instead of random/recency sampling.
- `prototype_shortlist` (explore, memory+prompt): compress each class to a TF-IDF
  centroid + one representative case; present a ranked hypothesis list to verify.

## Results
- similarity_retrieval: **82.0%** (+6 vs fewshot_all) → NEW FRONTIER (ctx 7286).
- prototype_shortlist: 74.0% (-2 vs fewshot_all, -8 vs best); ctx 2264.

## Why
- Retrieval of the closest solved cases gives the model sharp, query-specific evidence
  (offline proxy: true class in top-8 ~89% of the time). Direct k-NN beats sampling.
- Compressing to centroids + a single exemplar DISCARDS the raw nearest-case signal the
  LLM actually exploits, and coarse centroid ranking underperforms direct similarity.
  Cheaper context, but a clear accuracy loss.

## Takeaway for future iterations
- Keep raw nearest-case evidence; don't over-compress.
- The real bottleneck is DISCRIMINATING confusable classes (offline: plurality of top-8
  only ~65%, and recurring confusion clusters exist). Improve contrast/discrimination
  without throwing away raw cases. Retrieval vector quality also matters (shared
  template boilerplate dilutes similarity).
