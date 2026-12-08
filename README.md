# sample-amp-pred

A small, offline command-line tool that predicts general antibacterial activity for peptide
sequences using the classifier served by [sAMPle](https://sample-database.com.br), a knowledgebase
and machine-learning platform for bioactive peptides.

The trained model is bundled in this repository as a plain artifact
(`src/sample_amp_pred/data/general_antibacterial_model.pkl`, ~2.2 MB) — no network access, API
key, or the full sAMPle codebase is needed to run a prediction.

## What model this is

sAMPle trains a general antibacterial classifier plus 23 pathogen-specific potency classifiers.
Only the general classifier is served through sAMPle's own web portal and REST API as of
2026-11-25 — the 23 pathogen-specific ones were withdrawn from service after their calibrated
precision proved unreliable at deployment prevalence (see sAMPle's own manuscript for why). This
tool wraps that one served model: an XGBoost classifier, FLAML-searched over 586 features
(400 dipeptide-composition + 147 CTD + 28 amino-acid-composition + 11 physicochemical
descriptors), scored at its trained decision threshold of 0.5.

Held-out performance (13,333 peptides, 69.3% positive, 40% CD-HIT sequence-identity partition
against training): ROC-AUC 0.907, PR-AUC 0.651, precision 0.607, recall 0.623, F1 0.615.

This tool reproduces sAMPle's own feature computation exactly for a linear peptide (verified
bit-for-bit against sAMPle's live inference path on real holdout sequences — see
`CHECKS.md`). The one known gap: sAMPle's own server additionally corrects molecular weight and
net charge for peptides it has independently curated as cyclic or disulfide-bridged; that
curation database is internal to the sAMPle project and is not reproduced here, so every peptide
is scored as a linear chain. This affects only sequences in sAMPle's own curated cyclic-peptide
list, not arbitrary new sequences.

## Install

```bash
pip install .
# or, once published:
pip install sample-amp-pred
```

Requires Python ≥ 3.9. Pulls in `numpy`, `scikit-learn`, `xgboost`, `rdkit`, `peptides`,
`openpyxl`, `torch`, and `transformers` (for ESM-2 `k`-NN embeddings).

## Usage

### General antibacterial classification (default)
```bash
sample-amp-pred -i peptides.fasta -o predictions.csv -f csv -t 0.5
```

### Organism-specific potency regression (MIC / MBC / IC50, R² ≥ 0.50 verified)
```bash
# List all bundled models (general classifier + organism regressors + ESM-2 kNN models)
sample-amp-pred --list-models

# Predict raw concentration (in exact reported unit) + molar potency (-log10[M]) + Domain of Applicability
sample-amp-pred -m <model_key> -i peptides.fasta -o potency.csv
```

### 40% CD-HIT Calibrated ESM-2 *k*-NN Models (Activity Classes, Biological Targets & Potency)
```bash
# Activity class kNN prediction (e.g. knn_antibacterial, knn_anticancer, knn_antiviral)
sample-amp-pred -m knn_antibacterial -i peptides.fasta -o knn_antibacterial.csv

# Biological target kNN prediction (e.g. knn_escherichia_coli, knn_staphylococcus_aureus)
sample-amp-pred -m knn_escherichia_coli -i peptides.fasta -o knn_ecoli.csv

# Quantitative potency kNN prediction with 90% conformal PI (e.g. knn_escherichia_coli__mic)
sample-amp-pred -m knn_escherichia_coli__mic -i peptides.fasta -o knn_ecoli_mic.csv
```

ESM-2 *k*-NN models embed sequences with `facebook/esm2_t6_8M_UR50D` and search the bundled
55,879-peptide curated sAMPle cosine index (`data/knn/esm2_knn_index.npz`), reporting full
**Applicability Domain analysis** (`in_domain`, `trust_tier`, `max_similarity`, `mean_similarity`,
`n_eff_neighbors`, `epistemic_uncertainty`, `supporting_neighbors`, `abstained_reason`, and
`top_neighbors`), Wilson 95% lower confidence bounds (`lcb95`) for classification, and 90%
split-conformal prediction intervals (`pi90_*`) for potency regression. Queries below calibrated
support or similarity thresholds explicitly report `prediction=abstained` and `in_domain=False`.

| Flag | Meaning | Default |
|---|---|---|
| `-i`, `--input` | Input FASTA file | required (unless `--list-models`) |
| `-o`, `--output` | Output file path | required (unless `--list-models`) |
| `-f`, `--format` | `csv`, `xlsx`, or `json` | guessed from `-o`'s extension, else `csv` |
| `-m`, `--model` | `general_antibacterial`, any bundled regression key, or any ESM-2 *k*-NN key/id | `general_antibacterial` |
| `--list-models` | Print bundled classifier, regression, and ESM-2 *k*-NN models with AD thresholds | off |
| `-t`, `--threshold` | Probability (0–1) at or above which a peptide is labeled `active` (classifier only) | `0.5` (sAMPle's own trained cutoff) |

Regression models are strictly scoped to a single organism, assay metric, and reported unit
(never mixing units or metrics; µM preferred), trained with default XGBoost regression under
40% CD-HIT cluster-aware splitting, and bundled only if they pass the reliability gate
(`R² ≥ 0.50`, 95% bootstrap CI lower bound ≥ 0.10, y-randomization mean `R² ≤ 0.10`, and
normality-selected null significance `p < 0.05`). Every regression output reports both the
predicted **raw concentration** in the model's exact unit and standardized **molar potency**
(`−log₁₀[M]`), alongside standardized 5-NN **Domain of Applicability** status (`in_domain`,
`ad_distance`, `ad_threshold`).

Every output row carries the predicted **probability**, not just the active/inactive label — the
threshold only decides where the label's cut line sits; the probability is the model's actual
output.

```csv
id,sequence,probability,prediction,error
magainin_2,GIGKFLHSAKKFGKAFVGEIMNS,0.9058,active,
too_short,A,,error,sequence too short to score (minimum 2 residues)
```

A sequence this tool cannot score (too short, or carrying a non-standard residue) still gets a
row — with `prediction=error` and the reason in the `error` column — rather than being silently
dropped, so the output always has one row per FASTA entry.

## Benchmark results

`sample-amp-pred`, Macrel, AMPlify, AMPidentifier and amPEPpy were **all five run** — each
locally and offline, each in its own environment — against the same external-benchmark cohort of
968 peptides (126 active, 13.0% prevalence): the 40%-CD-HIT-partitioned holdout sAMPle's own
manuscript uses for this comparison. Every tool's classification for every sequence is a
repository artifact, not a number taken from a paper — see
[`benchmarks/README.md`](benchmarks/README.md) for exactly how each file was produced and how to
reproduce the `sample-amp-pred` column with only this package installed (the other four need the
full sAMPle repository and their own conda environments).

| Tool | n | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | Specificity | F1 | MCC |
|---|---|---|---|---|---|---|---|---|---|
| **sample-amp-pred** | 967 | **0.932** | **0.695** | **0.903** | **0.629** | 0.619 | **0.945** | **0.624** | **0.568** |
| Macrel | 967 | 0.887 | 0.585 | 0.821 | 0.406 | 0.802 | 0.824 | 0.539 | 0.482 |
| AMPlify | 967 | 0.907 | 0.607 | 0.665 | 0.275 | **0.960** | 0.621 | 0.428 | 0.393 |
| AMPidentifier | 967 | 0.881 | 0.549 | 0.615 | 0.246 | 0.944 | 0.566 | 0.390 | 0.344 |
| amPEPpy | 968 | 0.836 | 0.483 | 0.602 | 0.237 | 0.929 | 0.553 | 0.378 | 0.324 |

Every reference tool trades precision for recall more aggressively than `sample-amp-pred` does
at the shared 0.5 threshold — AMPlify's 0.960 recall against `sample-amp-pred`'s 0.619 costs it
roughly a third of its accuracy and specificity. The full per-sequence classification table is
`benchmarks/all_tools_predictions.csv`; the complete metrics (plus confusion matrices) are in
`benchmarks/all_tools_results.md`.

<p>
  <img src="benchmarks/plots/roc_curve.png" width="32%" alt="ROC curves, all five tools">
  <img src="benchmarks/plots/pr_curve.png" width="32%" alt="Precision-Recall curves, all five tools">
  <img src="benchmarks/plots/tool_comparison.png" width="32%" alt="ROC-AUC/PR-AUC, all five tools">
</p>

These freshly-measured numbers agree with sAMPle's own published ones for this exact model and
cohort to 3 decimal places on both ROC-AUC and PR-AUC, for all four reference tools
(`benchmarks/reference_tool_metrics.json` holds the published side) — this repository's own run
reproduces the manuscript's comparison rather than merely repeating its numbers.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## Provenance

The bundled model was exported from sAMPle's `data/sample_final_release/models/antibacterial/
general/any/classification/flaml.pkl` by stripping it to the three things this tool needs — the
fitted `xgboost.XGBClassifier`, its 586 training column names, and its calibrated threshold — so
loading it needs no dependency on the sAMPle codebase itself. See
[sample-database.com.br](https://sample-database.com.br] for the full platform, dataset, and the other
served/withdrawn models' own methodology.

## License

MIT (see `LICENSE`). The bundled model's training data and methodology belong to the sAMPle
project.
