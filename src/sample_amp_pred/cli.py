"""
sample-amp-pred -- score peptides for general antibacterial activity with sAMPle's bundled
classifier.

    sample-amp-pred -i peptides.fasta -o predictions.xlsx -f xlsx -t 0.5
"""
from __future__ import annotations

import argparse
import os
import sys

from . import __version__
from .io import (
    SUPPORTED_FORMATS,
    read_fasta,
    write_knn_classification_results,
    write_knn_potency_results,
    write_regression_results,
    write_results,
)
from .knn import (
    list_knn_models,
    predict_knn_classification,
    predict_knn_potency,
    resolve_knn_model,
)
from .model import (
    DEFAULT_THRESHOLD,
    list_regression_models,
    load_bundled_model,
    load_regression_model,
    predict,
    predict_regression,
)


def _infer_format(output_path: str) -> str | None:
    ext = os.path.splitext(output_path)[1].lstrip(".").lower()
    return ext if ext in SUPPORTED_FORMATS else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sample-amp-pred",
        description="Predict general antibacterial activity, organism-specific quantitative "
                    "potency (MIC/MBC/IC50), or 40% CD-HIT calibrated ESM-2 kNN bioactivity "
                    "and potency with Applicability Domain analysis (https://sample-database.com.br).",
    )
    parser.add_argument("-i", "--input", required=False, metavar="FASTA",
                        help="Input FASTA file of peptide sequences.")
    parser.add_argument("-o", "--output", required=False, metavar="FILE",
                        help="Output file path.")
    parser.add_argument("-f", "--format", choices=SUPPORTED_FORMATS, default=None,
                        help="Output format. Guessed from the output file's extension when "
                             "omitted; defaults to csv if that fails too.")
    parser.add_argument("-m", "--model", default="general_antibacterial", metavar="MODEL",
                        help="Model to run: 'general_antibacterial' (default classifier), any "
                             "bundled organism regression model key/target, or any ESM-2 kNN "
                             "model key/id (see --list-models).")
    parser.add_argument("--list-models", action="store_true",
                        help="List bundled classification, organism regression, and ESM-2 kNN "
                             "models with their validation & Applicability Domain thresholds.")
    parser.add_argument("-t", "--threshold", type=float, default=None, metavar="PROB",
                        help=f"Probability (0-1) at or above which a peptide is reported as "
                             f"'active' (general classifier only). Default: {DEFAULT_THRESHOLD}.")
    parser.add_argument("--version", action="version", version=f"sample-amp-pred {__version__}")
    return parser


def _print_models() -> None:
    print("Bundled sAMPle models:")
    print("  [classification] general_antibacterial  — General antibacterial classifier (586 seq features, AUC 0.907)")
    reg_models = list_regression_models()
    if not reg_models:
        print("  [regression]     (no organism regression models passed the R² >= 0.50 reliability gate)")
    else:
        for m in reg_models:
            h = m.get("holdout") or {}
            ad = m.get("applicability_domain") or {}
            r2 = h.get("r2")
            sp = h.get("spearman_r")
            rmse = h.get("rmse")
            ad_t = ad.get("threshold")
            print(
                f"  [regression]     {m['model_key']}  — {m['target']} | {m['metric']} ({m['unit']}) | "
                f"n={m.get('n_samples')} | R²={r2:.3f} ρ={sp:.3f} RMSE={rmse:.3f} | AD τ={ad_t:.2f}"
            )

    knn_models = list_knn_models()
    if knn_models:
        print("\nBundled ESM-2 kNN models (40% CD-HIT calibrated, cosine-neighborhood AD):")
        for m in knn_models:
            kind = m.get("knn_kind")
            h = m.get("holdout") or {}
            ht = m.get("high_trust_selective") or {}
            gate = m.get("gate") or {}
            if kind in ("activity_class", "biological_target"):
                tag = "knn-class" if kind == "activity_class" else "knn-target"
                auc = h.get("roc_auc")
                prec = ht.get("precision")
                sim_thr = gate.get("min_mean_sim")
                neff_thr = gate.get("min_support_neff")
                print(
                    f"  [{tag:10s}]   {m['model_key']}  — {m['target']} | n={m.get('n_samples')} | "
                    f"AUC={auc:.3f} HT-Prec={prec:.1%} | AD sim≥{sim_thr}, N_eff≥{neff_thr}"
                )
            else:
                r2 = h.get("r2")
                mae = ht.get("mae")
                pi90 = ht.get("pi90_coverage")
                sim_thr = gate.get("min_mean_sim")
                sig_thr = gate.get("max_sigma")
                print(
                    f"  [knn-potency]    {m['model_key']}  — {m['target']} | {m['metric']} (-log10[M]) | "
                    f"n={m.get('n_samples')} | HT R²={r2:.3f} MAE={mae:.3f} PI90={pi90:.1%} | "
                    f"AD sim≥{sim_thr}, σ≤{sig_thr}"
                )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_models:
        _print_models()
        return 0

    if not args.input or not args.output:
        parser.error("the following arguments are required: -i/--input, -o/--output")

    if args.threshold is not None and not (0.0 <= args.threshold <= 1.0):
        parser.error("--threshold must be between 0 and 1")

    fmt = args.format or _infer_format(args.output) or "csv"

    try:
        records = read_fasta(args.input)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    print(f"Loaded {len(records)} sequence(s) from {args.input}", file=sys.stderr)

    model_name = (args.model or "general_antibacterial").strip()
    if model_name.lower() in ("general_antibacterial", "antibacterial", "default", "classifier"):
        threshold = DEFAULT_THRESHOLD if args.threshold is None else args.threshold
        bundle = load_bundled_model()
        results = predict(records, bundle, threshold)

        n_errors = sum(1 for r in results if r.error)
        n_active = sum(1 for r in results if r.prediction == "active")
        if n_errors:
            print(f"warning: {n_errors} of {len(results)} sequence(s) could not be scored "
                  f"(see the 'error' column)", file=sys.stderr)
        print(f"{n_active} of {len(results) - n_errors} scored sequence(s) predicted active "
              f"at threshold {threshold}", file=sys.stderr)

        write_results(results, args.output, fmt)
        print(f"Wrote {args.output} ({fmt})", file=sys.stderr)
        return 0

    knn_entry = resolve_knn_model(model_name)
    if knn_entry is not None:
        try:
            if knn_entry.get("learning_task") == "regression":
                pot_results = predict_knn_potency(records, knn_entry)
                n_errors = sum(1 for r in pot_results if r.error)
                n_in_dom = sum(1 for r in pot_results if r.in_domain is True)
                n_pred = sum(1 for r in pot_results if r.prediction == "predicted")
                if n_errors:
                    print(f"warning: {n_errors} of {len(pot_results)} sequence(s) could not be scored "
                          f"(see the 'error' column)", file=sys.stderr)
                print(
                    f"Scored {len(pot_results) - n_errors} sequence(s) with {knn_entry['model_key']} "
                    f"({n_pred} predicted within Applicability Domain, {n_in_dom} in domain)",
                    file=sys.stderr,
                )
                write_knn_potency_results(pot_results, args.output, fmt)
            else:
                cls_results = predict_knn_classification(records, knn_entry)
                n_errors = sum(1 for r in cls_results if r.error)
                n_in_dom = sum(1 for r in cls_results if r.in_domain is True)
                n_active = sum(1 for r in cls_results if r.prediction == "active")
                if n_errors:
                    print(f"warning: {n_errors} of {len(cls_results)} sequence(s) could not be scored "
                          f"(see the 'error' column)", file=sys.stderr)
                print(
                    f"Scored {len(cls_results) - n_errors} sequence(s) with {knn_entry['model_key']}: "
                    f"{n_active} active, {n_in_dom} within Applicability Domain",
                    file=sys.stderr,
                )
                write_knn_classification_results(cls_results, args.output, fmt)
            print(f"Wrote {args.output} ({fmt})", file=sys.stderr)
            return 0
        except (FileNotFoundError, RuntimeError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1

    try:
        reg_bundle = load_regression_model(model_name)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    reg_results = predict_regression(records, reg_bundle)
    n_errors = sum(1 for r in reg_results if r.error)
    n_in_dom = sum(1 for r in reg_results if r.in_domain is True)
    if n_errors:
        print(f"warning: {n_errors} of {len(reg_results)} sequence(s) could not be scored "
              f"(see the 'error' column)", file=sys.stderr)
    print(
        f"Scored {len(reg_results) - n_errors} sequence(s) for {reg_bundle.target} "
        f"{reg_bundle.metric} ({reg_bundle.unit}); {n_in_dom} within Domain of Applicability",
        file=sys.stderr,
    )
    write_regression_results(reg_results, args.output, fmt)
    print(f"Wrote {args.output} ({fmt})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
