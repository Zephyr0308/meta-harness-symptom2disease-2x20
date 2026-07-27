# Dataset Provenance

This focused artifact keeps only `symptom_diagnosis/`, copied by the upstream
Meta-Harness release from:

`metaevo-ai/mce-artifact/env/symptom_diagnosis/data`

The fixed files used by the experiment are:

- `train.jsonl`: 200 examples
- `val.jsonl`: 50 examples
- `test.jsonl`: 212 examples

The loader and evaluator modules retain the upstream generic interfaces, but no
other dataset payloads are included in this publication.

This dataset is included for research reproduction and is not intended for
clinical diagnosis or deployment.
