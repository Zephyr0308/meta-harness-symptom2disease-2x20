# Iteration 16 report

Dataset: Symptom2Disease (22-class, 50 val). Frontier entering iter16: reasoning_recovery_commit
96.0% (48/50) = router + word-TFIDF k-NN demos + content margin/off-manifold/NB gates + reasoning
recovery. Val saturated (2 residual errors are label-noise/atypical-tail).

## What changed
- `payload_focus_demos` (exploit): keep retrieval SET/order + routing + full commit layer + full-input
  QUERY byte-identical, but render each demo as payload->label only (strip the ~639-char shared prefix
  + 53-char suffix so the boilerplate is not repeated k times). Only the demo TEXT the model reads changes.
- `soft_consensus_commit` (explore): replace the DISCRETE raw label-count support estimator with a
  CONTINUOUS similarity-weighted, multi-view (word + char-3-5-gram payload) consensus MASS, used
  uniformly for corroboration/rescue, rival eligibility, every override target, and the veto/NB support
  guards. The proven margin-flip kept its exact word-count firing floor.

## Results
- payload_focus_demos: **92.0% (-4.0)**. Compressing the demo block perturbed generation and regressed -
  the 5th confirmation that changing WHAT THE MODEL READS (even losing only boilerplate) hurts this model.
- soft_consensus_commit: **94.0% (-2.0)**. Swapping the support estimator under the gates changed which
  gates fire and broke proven behaviour, even with the count-floor guard on the margin-flip.

## Takeaway
- Two more confirmations of the central asymmetry: (a) any change to the demo/prompt channel regresses;
  (b) even swapping the SUPPORT ESTIMATOR feeding the commit gates (not just adding a signal) regresses.
- The ONLY safe edits remain: keep generation byte-identical AND keep the existing gates' firing logic
  intact, adding a NEW, structurally-independent corroboration signal (cross_view style) or a NEW gate
  that fires disjointly. Do NOT re-plumb the shared support estimator. Val stays saturated at 96%; bet
  test generalization via higher-recall corroboration / rescue that never overrides a corroborated answer.
