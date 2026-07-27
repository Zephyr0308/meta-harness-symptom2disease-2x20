# Iteration 10 report

Dataset: Symptom2Disease (22-class). Frontier entering iter10: pairwise_runoff_commit /
retrieval_reliability_router 90.0% (TF-IDF k-NN k=8 -> reliability gate routes demos vs
demo-free + snap/corroboration commit). First iteration to use the LABEL signal in retrieval.

## What changed
- `discriminative_term_retrieval` (exploit): reweight each TF-IDF term by class-CONCENTRATION
  (1 - normalised label entropy of the cases containing it) so corpus-constant scaffold/generic
  narrative is damped and single-class hallmark terms dominate; select demos + corroboration set
  in that space. Reliability gate kept on the ORIGINAL TF-IDF space (routing byte-identical).
- `discriminative_overlap_retrieval` (explore): sparse discriminative keyword-SET overlap -
  presence-based (no term-freq, no length norm), score = conc*idf mass of shared high-signal
  tokens; unsupervised TF-IDF fallback when the query has no discriminative tokens.

## Results
- discriminative_term_retrieval: **88.0%** (-2.0).
- discriminative_overlap_retrieval: **84.0%** (-6.0).

## Why
- Both sharpened offline LOO metrics (nn-label-acc 0.70->0.765/0.80, recall@8 0.89->0.95/0.965)
  yet regressed on val: better neighbour SELECTION does not help because the residual errors are
  not recall failures - the model overrides CORRECT neighbour labels with its clinical prior
  (asthma->pneumonia). Reweighting also perturbs which cases the gate routes and the exact demo
  set the commit layer depends on, costing more than it gains. Presence-based overlap discarded
  verbosity/frequency signal and regressed hard.

## Takeaway
- Retrieval-representation changes are now 0/6 (differential, dense, bm25, subword, disc-term,
  disc-overlap all <90). Offline LOO recall gains DO NOT translate to val accuracy.
- The bottleneck is the model's label-vs-prior conflict, not neighbour recall. Stop tuning
  retrieval; attack how the model USES evidence (discriminative features) or the commit decision.
