# Iteration 3 report

Dataset: Symptom2Disease (22-class). Frontier entering iter3: similarity_retrieval
82.0% (TF-IDF k-NN, k=8, flat nearest-first). Baselines: no_memory 60, fewshot_all.

## What changed
- `hierarchical_shortlist` (exploit, selection): two-stage coarse-to-fine - stage 1
  asks the model for a ranked candidate shortlist from flat nearest cases; stage 2
  re-retrieves class-balanced evidence for those candidates for the final answer.
- `retrieval_ensemble_vote` (explore, selection): majority vote over three retrieval
  views (near / tight / coverage), ties broken toward the frontier NEAR view.

## Results
- hierarchical_shortlist: **80.0%** (-2 vs frontier).
- retrieval_ensemble_vote: **82.0%** (+0, tie).

## Why
- Hierarchical regressed: the 2nd hop reorganises evidence away from flat
  nearest-first and a two-call pipeline compounds stage-1 recall errors - the same
  "reorganise/refine hurts" pattern as iters 1-2.
- Ensemble only tied: voting pulls answers toward RETRIEVAL CONSENSUS. Cache-
  reconstructed val (this iter) shows the model beats neighbour plurality 12-4 on
  their 19 disagreements, so any consensus/vote mechanism has negative headroom.

## Takeaway
- 82% is the strong 8B reasoner's ceiling under flat k-NN; reorganisation, coarse-
  to-fine, diversity and voting are exhausted. Stop attacking SELECTION (C, over-
  explored iters 1-3). Untapped (from cache traces): (a) OUTPUT robustness - ~1/50
  loses to a runaway <think> with no final_answer, fixable by a commit fallback;
  (b) REPRESENTATION - demos are ~80% shared boilerplate. Target A and B, not C.
