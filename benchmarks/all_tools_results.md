# Full classification results, all five tools

Every metric below was computed by this repository from per-sequence classifications -- sample-amp-pred's own CLI output, and the four reference tools run locally and offline (Macrel/AMPlify/AMPidentifier/amPEPpy, each in its own conda environment) -- against the same 967-968-sequence external-benchmark cohort, at the shared threshold 0.5. None of these numbers are copied from sAMPle's manuscript.

| Tool | n | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | Specificity | F1 | MCC |
|---|---|---|---|---|---|---|---|---|---|
| **sample-amp-pred** | 967 | 0.932 | 0.695 | 0.903 | 0.629 | 0.619 | 0.945 | 0.624 | 0.568 |
| Macrel | 967 | 0.887 | 0.585 | 0.821 | 0.406 | 0.802 | 0.824 | 0.539 | 0.482 |
| AMPlify | 967 | 0.907 | 0.607 | 0.665 | 0.275 | 0.960 | 0.621 | 0.428 | 0.393 |
| AMPidentifier | 967 | 0.881 | 0.549 | 0.615 | 0.246 | 0.944 | 0.566 | 0.390 | 0.344 |
| amPEPpy | 968 | 0.836 | 0.483 | 0.602 | 0.237 | 0.929 | 0.553 | 0.378 | 0.324 |

## Confusion matrices (threshold 0.5)

| Tool | TP | FP | FN | TN |
|---|---|---|---|---|
| sample-amp-pred | 78 | 46 | 48 | 795 |
| Macrel | 101 | 148 | 25 | 693 |
| AMPlify | 121 | 319 | 5 | 522 |
| AMPidentifier | 119 | 365 | 7 | 476 |
| amPEPpy | 117 | 376 | 9 | 466 |
