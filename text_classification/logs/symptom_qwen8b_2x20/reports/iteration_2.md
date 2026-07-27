# Iteration 2 report

Dataset: Symptom2Disease. Frontier entering iter2: similarity_retrieval 82.0%
(TF-IDF k-NN, k=8, flat nearest-first). Baselines: no_memory 60, fewshot_all 76.

## What changed
- `differential_retrieval` (exploit, selection+prompt): MMR diversity selection
  (relevance - redundancy) over a boilerplate-stripped TF-IDF space, survivors
  regrouped into a labelled contrastive category panel.
- `contrastive_field_guide` (explore, learn+memory): LLM distils a per-class
  one-line signature + its nearest confusable class, shown as a field guide.

## Results
- differential_retrieval: **78.0%** (-4 vs frontier).
- contrastive_field_guide: **74.0%** (-8 vs frontier).

## Why (both regressed)
- MMR forces TEXT diversity, swapping strong nearest cases for less-relevant ones.
  Offline LOO confirms: KNN plurality FALLS as the neighbourhood widens (0.69@k4
  -> 0.65@k8 -> 0.58@k16). Boilerplate-drop + group-by-class broke the winning
  flat nearest-first ordering the LLM exploits.
- Field guide repeats iter1's centroid mistake: distilling/compressing DISCARDS
  the raw nearest-case signal; an 8B model's signatures are noisy.

## Takeaway
- Keep raw cases + flat nearest-first; don't diversify, reorganize, or summarize.
- LLM already discriminates well: 82% >> ~65% KNN vote. Two untouched levers:
  (a) RECALL GAP - at k=8 the true class is absent ~11% of the time (guaranteed
  loss); union of 3 diverse views raises coverage to ~0.945.
  (b) ROBUSTNESS on coherent confusion clusters. Attack via coverage, ensemble
  voting, or coarse-to-fine refinement - NOT diversity or distillation.
