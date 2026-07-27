# Iteration 15 report

Dataset: Symptom2Disease (22-class, 50 val). Frontier entering iter15: reasoning_recovery_commit
96.0% (48/50) = router + word-TFIDF k-NN demos + content margin/off-manifold/NB gates + reasoning
recovery. Val saturated (2 residual errors are label-noise/atypical-tail, unrecoverable).

## What changed
- `rank_fusion_retrieval` (explore): replace the single word-TFIDF selector with reciprocal-rank
  fusion over 3 views (word, char 3-5-gram payload, class-concentration TFIDF) for BOTH the demos
  and every commit signal; routing gate kept on the base word space.
- `cross_view_corroboration` (exploit): keep demos byte-identical; add a char-ngram payload view
  ONLY as a corroboration channel - keep any answer the 2nd view backs, prefer a two-view
  consensus class as the veto/fallback target. Generation + flips unchanged.

## Results
- rank_fusion_retrieval: **92.0% (-4.0)**. Changing the DEMO set (what the model sees) perturbed
  generation and regressed - consistent with every prior selection change (differential -4, bm25
  -8, subword -4, discriminative_term -2, discriminative_overlap -6).
- cross_view_corroboration: **96.0% (+0.0)**. Byte-identical generation held val; the char view
  only widens corroboration recall (LOO word|char recall@8 0.89->0.93), a test-set generaliser.

## Takeaway
- CONFIRMED asymmetry: changing demos -> regression; adding independent CORROBORATION signals with
  generation byte-identical -> safe tie (test-only upside). Multi-view helps recall but only when
  kept OUT of the demo channel.
- Val remains saturated at 96%. Two untapped levers per iter14: (1) the demo PROMPT is ~79%
  repeated boilerplate (639-char prefix x8) - compressible; (2) a better SUPPORT estimator than
  raw label-count (LOO: sim-weighted multi-view mass picks true class 0.76 vs 0.67 raw). Both keep
  the retrieved SET fixed. Next: attack these, not more count-based commit gates.
