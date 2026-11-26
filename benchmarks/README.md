# Benchmark artifacts

This directory holds the external-benchmark cohort sAMPle's own manuscript scores its general
antibacterial classifier against (alongside Macrel, AMPlify, AMPidentifier and amPEPpy), a
real per-sequence classification from **all five tools** on it (not just `sample-amp-pred`'s
own), and the resulting metrics and plots — so every number in the main `README.md` can be
checked against something concrete rather than taken on faith.

| File | What it is |
|---|---|
| `external_holdout.fasta` | The benchmark cohort: 968 peptide sequences, a 40%-CD-HIT-partitioned sample of the model's own training holdout. |
| `external_holdout_labels.csv` | Ground-truth label (1 = active, 0 = inactive/decoy) for each sequence above. |
| `predictions.csv` | `sample-amp-pred`'s own output on `external_holdout.fasta` (`sample-amp-pred -i external_holdout.fasta -o predictions.csv`), including the one sequence it refuses to score and why. |
| `all_tools_scores.json` | Raw per-sequence scores for the four reference tools — Macrel, AMPlify, AMPidentifier, amPEPpy — each run **locally and offline**, in its own conda environment, against the identical 968 sequences. Not published numbers: this repository ran them. |
| `all_tools_predictions.csv` | One row per sequence, one probability + prediction column per tool (all five), plus the ground-truth label — the full head-to-head classification table. |
| `all_tools_results.json` / `all_tools_results.md` | Metrics (ROC-AUC, PR-AUC, accuracy, precision, recall, specificity, F1, MCC, confusion matrix) computed fresh from `all_tools_predictions.csv`, for every tool — not copied from the manuscript. |
| `reference_tool_metrics.json` | sAMPle's own **published** aggregate metrics for the same four tools on this same cohort — kept for comparison, to show this repository's freshly-measured numbers agree with them (they do, to 3 decimal places on both ROC-AUC and PR-AUC for every tool). |
| `plots/roc_curve.png`, `plots/pr_curve.png` | ROC and Precision-Recall curves for all five tools, from `all_tools_predictions.csv`. |
| `plots/tool_comparison.png` | All five tools' ROC-AUC/PR-AUC, measured fresh, side by side. |

## Where the cohort comes from

sAMPle's own `sample.benchmark` module reconstructs a fixed, seeded sample of the general
antibacterial classifier's training holdout (`BENCHMARK_SAMPLE_SIZE=1000`, `seed=0`) and compares
every tool at the conventional 0.5 threshold on identical sequences. `external_holdout.fasta` and
`external_holdout_labels.csv` are that exact reconstruction, exported once (from inside the
sAMPle repository, which this package does not depend on at runtime) with:

```python
import sample.benchmark as B

sequences, y_true, entry_ids, df = B._holdout_eval_set(
    "antibacterial/general/any/classification/flaml",
    "data/sample_final_release/final_dataset.csv",
    "data/sample_raw_release/activities.csv",
)
```

## Where the four reference tools' classifications come from

Also from inside the sAMPle repository (each tool needs its own conda environment —
`sample-macrel`, `sample-amplify`, `sample-ampidentifier`, `sample-ampeppy` — none of which this
package depends on), using the same machinery sAMPle's own manuscript benchmark uses, run
directly against `external_holdout.fasta`'s sequences:

```python
import sample.benchmark as B

for tool in B.REFERENCE_TOOLS:
    if tool.display_name in {"Macrel", "AMPlify", "AMPidentifier", "amPEPpy"}:
        result = B.reference_scores(tool, sequences)   # {"available", "scores", "labels"}
```

This is a real run, not a copy of the manuscript's numbers: Macrel took 62s, AMPidentifier 132s,
amPEPpy 103s, and AMPlify — by far the slowest, a full deep-learning forward pass per chunk —
2,302s (~38 min) for all 968 sequences.

## Reproducing `predictions.csv` (the `sample-amp-pred` column only)

Only `sample-amp-pred` itself is needed for this part — no sAMPle checkout required:

```bash
pip install .   # from the repository root
sample-amp-pred -i benchmarks/external_holdout.fasta -o /tmp/predictions.csv -f csv -t 0.5
```

The one sequence with a non-standard residue (`SAMPLE_DECOY_00049796`, residue `B`) is expected
to come back as `prediction=error` rather than scored — see `all_tools_results.md` for why that
leaves exactly 967 scored sequences for every tool except amPEPpy (968 — it never refuses a
sequence, including degenerate ones; see its own docstring in `sample/peptide_predictors.py`).

Reproducing the other four tools' columns needs the full sAMPle repository and its per-tool
conda environments (see the previous section) — this package has no path to run them on its own.
