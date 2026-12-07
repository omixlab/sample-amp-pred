"""Reading a FASTA file of peptides and writing prediction results in csv/xlsx/json."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import List, Tuple

from .knn import KnnClassificationResult, KnnPotencyResult
from .model import PredictionResult, RegressionPredictionResult

SUPPORTED_FORMATS = ("csv", "xlsx", "json")


def read_fasta(path: str) -> List[Tuple[str, str]]:
    """
    :param path: Path to a FASTA file.
    :returns: ``(identifier, sequence)`` pairs in file order. The identifier is the header line
        up to the first whitespace, with the leading ``>`` removed; unnamed leading sequences
        (a malformed file with no header at all) are named ``peptide_1``, ``peptide_2``, ... .
    :raises ValueError: If the file holds no sequences at all.
    """
    records: List[Tuple[str, str]] = []
    identifier: str | None = None
    chunks: List[str] = []

    def flush() -> None:
        if chunks:
            name = identifier or f"peptide_{len(records) + 1}"
            records.append((name, "".join(chunks)))

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                identifier = line[1:].strip().split()[0] if line[1:].strip() else None
                chunks = []
                continue
            chunks.append(line)
    flush()

    if not records:
        raise ValueError(f"No FASTA sequences found in {path!r}")
    return records


def _write_tabular(
    columns: Tuple[str, ...],
    rows: List[dict],
    path: str,
    fmt: str,
    sheet_name: str = "predictions",
) -> None:
    fmt = fmt.lower()
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format {fmt!r}; choose one of {SUPPORTED_FORMATS}")
    if fmt == "csv":
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    elif fmt == "json":
        Path(path).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    else:
        from openpyxl import Workbook
        from openpyxl.styles import Font

        wb = Workbook()
        ws = wb.active
        ws.title = sheet_name
        ws.append(list(columns))
        for cell in ws[1]:
            cell.font = Font(bold=True)
        for row in rows:
            ws.append([row[c] for c in columns])
        for column_cells in ws.columns:
            length = max(
                len(str(cell.value)) if cell.value is not None else 0
                for cell in column_cells
            )
            ws.column_dimensions[column_cells[0].column_letter].width = min(max(length + 2, 10), 60)
        wb.save(path)


def write_results(results: List[PredictionResult], path: str, fmt: str) -> None:
    """
    :param results: In the order they should be written.
    :param path: Output file path.
    :param fmt: One of :data:`SUPPORTED_FORMATS`.
    """
    _write_tabular(_COLUMNS, _rows(results), path, fmt, sheet_name="predictions")


_COLUMNS = ("id", "sequence", "probability", "prediction", "error")


def _rows(results: List[PredictionResult]) -> List[dict]:
    return [
        {
            "id": r.identifier,
            "sequence": r.sequence,
            "probability": r.probability,
            "prediction": r.prediction,
            "error": r.error or "",
        }
        for r in results
    ]


_REGRESSION_COLUMNS = (
    "id",
    "sequence",
    "raw_value",
    "unit",
    "potency_neg_log10_M",
    "potency_note",
    "predicted_neg_log10_unit",
    "in_domain",
    "ad_distance",
    "ad_threshold",
    "error",
)


def _regression_rows(results: List[RegressionPredictionResult]) -> List[dict]:
    return [
        {
            "id": r.identifier,
            "sequence": r.sequence,
            "raw_value": r.raw_value,
            "unit": r.unit,
            "potency_neg_log10_M": r.potency,
            "potency_note": r.potency_note,
            "predicted_neg_log10_unit": r.neg_log10_value,
            "in_domain": r.in_domain,
            "ad_distance": r.ad_distance,
            "ad_threshold": r.ad_threshold,
            "error": r.error or "",
        }
        for r in results
    ]


def write_regression_results(
    results: List[RegressionPredictionResult], path: str, fmt: str
) -> None:
    """Writes organism-metric-unit regression predictions in csv, json, or xlsx."""
    _write_tabular(
        _REGRESSION_COLUMNS, _regression_rows(results), path, fmt, sheet_name="potency_predictions"
    )


_KNN_CLASSIFICATION_COLUMNS = (
    "id",
    "sequence",
    "probability",
    "lcb95",
    "prediction",
    "trust_tier",
    "in_domain",
    "max_similarity",
    "mean_similarity",
    "n_eff_neighbors",
    "epistemic_uncertainty",
    "supporting_neighbors",
    "abstained_reason",
    "top_neighbors",
    "error",
)


def _knn_classification_rows(results: List[KnnClassificationResult]) -> List[dict]:
    return [
        {
            "id": r.identifier,
            "sequence": r.sequence,
            "probability": r.probability,
            "lcb95": r.lcb95,
            "prediction": r.prediction,
            "trust_tier": r.trust_tier,
            "in_domain": r.in_domain,
            "max_similarity": r.max_similarity,
            "mean_similarity": r.mean_similarity,
            "n_eff_neighbors": r.n_eff_neighbors,
            "epistemic_uncertainty": r.epistemic_uncertainty,
            "supporting_neighbors": r.supporting_neighbors,
            "abstained_reason": r.abstained_reason or "",
            "top_neighbors": r.top_neighbors,
            "error": r.error or "",
        }
        for r in results
    ]


def write_knn_classification_results(
    results: List[KnnClassificationResult], path: str, fmt: str
) -> None:
    """Writes ESM-2 kNN classification predictions and Applicability Domain metrics."""
    _write_tabular(
        _KNN_CLASSIFICATION_COLUMNS,
        _knn_classification_rows(results),
        path,
        fmt,
        sheet_name="knn_predictions",
    )


_KNN_POTENCY_COLUMNS = (
    "id",
    "sequence",
    "predicted_uM",
    "pi90_uM_low",
    "pi90_uM_high",
    "potency_neg_log10_M",
    "pi90_potency_low",
    "pi90_potency_high",
    "uncertainty_sigma",
    "prediction",
    "trust_tier",
    "in_domain",
    "max_similarity",
    "mean_similarity",
    "n_eff_neighbors",
    "epistemic_uncertainty",
    "supporting_neighbors",
    "abstained_reason",
    "top_neighbors",
    "error",
)


def _knn_potency_rows(results: List[KnnPotencyResult]) -> List[dict]:
    return [
        {
            "id": r.identifier,
            "sequence": r.sequence,
            "predicted_uM": r.predicted_uM,
            "pi90_uM_low": r.pi90_uM_low,
            "pi90_uM_high": r.pi90_uM_high,
            "potency_neg_log10_M": r.potency_neg_log10_M,
            "pi90_potency_low": r.pi90_potency_low,
            "pi90_potency_high": r.pi90_potency_high,
            "uncertainty_sigma": r.uncertainty_sigma,
            "prediction": r.prediction,
            "trust_tier": r.trust_tier,
            "in_domain": r.in_domain,
            "max_similarity": r.max_similarity,
            "mean_similarity": r.mean_similarity,
            "n_eff_neighbors": r.n_eff_neighbors,
            "epistemic_uncertainty": r.epistemic_uncertainty,
            "supporting_neighbors": r.supporting_neighbors,
            "abstained_reason": r.abstained_reason or "",
            "top_neighbors": r.top_neighbors,
            "error": r.error or "",
        }
        for r in results
    ]


def write_knn_potency_results(
    results: List[KnnPotencyResult], path: str, fmt: str
) -> None:
    """Writes ESM-2 kNN quantitative potency predictions and Applicability Domain metrics."""
    _write_tabular(
        _KNN_POTENCY_COLUMNS,
        _knn_potency_rows(results),
        path,
        fmt,
        sheet_name="knn_potency",
    )
