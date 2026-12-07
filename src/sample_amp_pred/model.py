"""
Loads the bundled sAMPle general antibacterial classifier and scores peptide sequences with it.

The model file (``data/general_antibacterial_model.pkl``) is a plain dict -- a fitted
``xgboost.XGBClassifier``, its training column order, and its calibrated decision threshold --
exported from sAMPle's own served model artifact. It carries no dependency on the sAMPle
codebase itself, only on ``xgboost``/``scikit-learn`` (to unpickle the classifier) and ``numpy``.
"""
from __future__ import annotations

import importlib.resources
import json
import math
import pickle
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import features

MODEL_RESOURCE = ("sample_amp_pred.data", "general_antibacterial_model.pkl")
REGRESSION_MANIFEST_RESOURCE = ("sample_amp_pred.data", "regression_manifest.json")
REGRESSION_DATA_SUBDIR = "regression"

#: sAMPle's own calibrated operating point for this model, used when the caller passes no
#: threshold of their own. This is the general antibacterial classifier specifically: it predates
#: the out-of-fold threshold calibration sAMPle's pathogen-specific classifiers use (see that
#: project's own manuscript), so its trained threshold is the conventional 0.5 -- not a value
#: this tool invented.
DEFAULT_THRESHOLD = 0.5


@dataclass(frozen=True)
class ModelBundle:
    estimator: Any
    columns: Tuple[str, ...]
    threshold: float
    namespace: str
    holdout_metrics: Dict[str, float]


@dataclass(frozen=True)
class RegressionModelBundle:
    estimator: Any
    columns: Tuple[str, ...]
    model_key: str
    model_id: str
    target: str
    metric: str
    unit: str
    target_scale: str
    holdout_metrics: Dict[str, Any]
    scaler: Any = None
    applicability_domain: Optional[Dict[str, Any]] = None


def load_bundled_model() -> ModelBundle:
    """
    :returns: The bundled model, ready to score feature matrices built by
        :func:`sample_amp_pred.features.build_feature_matrix` with ``.columns``.
    :raises FileNotFoundError: If the package was installed without its data file (should not
        happen through a normal ``pip install`` of this distribution).
    """
    package, filename = MODEL_RESOURCE
    data = importlib.resources.files(package).joinpath(filename).read_bytes()
    bundle = pickle.loads(data)
    return ModelBundle(
        estimator=bundle["estimator"],
        columns=tuple(bundle["columns"]),
        threshold=float(bundle.get("threshold", DEFAULT_THRESHOLD)),
        namespace=str(bundle.get("namespace", "antibacterial/general/any/classification")),
        holdout_metrics=dict(bundle.get("holdout_metrics", {})),
    )


def list_regression_models() -> List[Dict[str, Any]]:
    """
    Returns metadata for every bundled reliable (R² >= 0.50, 40% CD-HIT cluster-isolated)
    organism-metric-unit XGBoost regression model, ordered with ``uM`` preferred first.
    """
    package, filename = REGRESSION_MANIFEST_RESOURCE
    res = importlib.resources.files(package).joinpath(filename)
    if not res.is_file():
        return []
    payload = json.loads(res.read_text(encoding="utf-8"))
    models = payload.get("models")
    return list(models) if isinstance(models, list) else []


def load_regression_model(model_selector: str) -> RegressionModelBundle:
    """
    Loads one bundled organism-metric-unit XGBoost regression model by ``model_key``
    (e.g. ``escherichia_coli__mic__um``), full ``model_id``, or organism name (selecting the
    preferred ``uM`` model first when multiple exist).
    """
    needle = str(model_selector or "").strip().lower()
    if not needle:
        raise ValueError("No regression model identifier supplied.")

    entries = list_regression_models()
    chosen = next(
        (
            m for m in entries
            if str(m.get("model_key", "")).lower() == needle
            or str(m.get("model_id", "")).lower() == needle
        ),
        None,
    )
    if chosen is None:
        chosen = next(
            (m for m in entries if str(m.get("target", "")).strip().lower() == needle),
            None,
        )
    if chosen is None:
        available = ", ".join(str(m.get("model_key")) for m in entries[:10])
        raise FileNotFoundError(
            f"Unknown organism regression model {model_selector!r}. "
            f"Run with --list-models to view available models"
            + (f" (e.g. {available})." if available else ".")
        )

    package = REGRESSION_MANIFEST_RESOURCE[0]
    pkl_res = importlib.resources.files(package).joinpath(REGRESSION_DATA_SUBDIR, chosen["filename"])
    bundle = pickle.loads(pkl_res.read_bytes())
    return RegressionModelBundle(
        estimator=bundle["estimator"],
        columns=tuple(bundle["columns"]),
        model_key=str(bundle.get("model_key") or chosen["model_key"]),
        model_id=str(bundle.get("model_id") or chosen["model_id"]),
        target=str(bundle.get("target") or chosen["target"]),
        metric=str(bundle.get("metric") or chosen["metric"]),
        unit=str(bundle.get("unit") or chosen["unit"]),
        target_scale=str(bundle.get("target_scale") or chosen.get("target_scale") or ""),
        holdout_metrics=dict(bundle.get("holdout_metrics") or chosen.get("holdout") or {}),
        scaler=bundle.get("scaler"),
        applicability_domain=bundle.get("applicability_domain"),
    )


@dataclass(frozen=True)
class PredictionResult:
    identifier: str
    sequence: str
    probability: float | None
    prediction: str
    error: str | None = None


@dataclass(frozen=True)
class RegressionPredictionResult:
    identifier: str
    sequence: str
    raw_value: float | None
    unit: str
    potency: float | None
    potency_note: str
    neg_log10_value: float | None
    in_domain: bool | None = None
    ad_distance: float | None = None
    ad_threshold: float | None = None
    error: str | None = None


def _compute_raw_and_potency(
    pred_neg_log10: float, unit: str, sequence: str
) -> Tuple[float, Optional[float], str]:
    """Converts predicted ``-log10(value_in_unit)`` into raw value and molar potency ``-log10[M]``."""
    raw_value = float(10.0 ** (-float(pred_neg_log10)))
    u = str(unit or "").strip()
    if u == "uM":
        return raw_value, float(6.0 + float(pred_neg_log10)), "exact"
    if u == "nM":
        return raw_value, float(9.0 + float(pred_neg_log10)), "exact"
    if u in ("ug/mL", "mg/mL", "ng/mL") and sequence:
        try:
            import peptides as pep_lib

            mw = float(pep_lib.Peptide(sequence).molecular_weight())
            if mw > 0.0 and math.isfinite(mw):
                factor = {"mg/mL": 1.0, "ug/mL": 1e-3, "ng/mL": 1e-6}[u]
                molar = (raw_value * factor) / mw
                if molar > 0.0 and math.isfinite(molar):
                    return raw_value, float(-math.log10(molar)), "mw_derived"
        except Exception:
            pass
    return raw_value, None, "unavailable"


def _evaluate_applicability_domain(
    matrix: np.ndarray, bundle: RegressionModelBundle
) -> Tuple[List[Optional[bool]], List[Optional[float]], Optional[float]]:
    """
    Standardized k-NN distance applicability domain check, identical to sAMPle's AMP prediction
    model (mean Euclidean distance to the k nearest training peptides <= training mean + 3 SD).
    """
    n = len(matrix)
    scaler = bundle.scaler
    ad = bundle.applicability_domain
    if scaler is None or not ad or ad.get("index") is None:
        return [None] * n, [None] * n, None
    try:
        k = int(ad.get("k") or 0)
        threshold = float(ad["threshold"])
        if k < 1 or not math.isfinite(threshold):
            return [None] * n, [None] * n, None
        X_scaled = scaler.transform(matrix)
        dists, _ = ad["index"].kneighbors(X_scaled, n_neighbors=k)
        mean_d = dists.mean(axis=1)
        flags = [bool(d <= threshold) for d in mean_d]
        distances = [float(d) if math.isfinite(float(d)) else None for d in mean_d]
        return flags, distances, threshold
    except Exception:
        return [None] * n, [None] * n, None


def predict(records: Sequence[Tuple[str, str]], bundle: ModelBundle,
            threshold: float) -> List[PredictionResult]:
    """
    Scores `records` against the general antibacterial classifier.

    :param records: ``(identifier, raw_sequence)`` pairs, in the order they should be reported.
    :param bundle: From :func:`load_bundled_model`.
    :param threshold: Probability at or above which a peptide is reported as ``active``.
    :returns: One :class:`PredictionResult` per record, in the same order. A record whose
        sequence cannot be scored (empty, too short, or carrying a non-standard residue) gets
        ``probability=None`` and its ``error`` set, rather than being silently dropped -- every
        input FASTA entry gets exactly one output row.
    """
    scorable: List[int] = []
    cleaned: List[str] = []
    results: List[PredictionResult] = [None] * len(records)  # type: ignore[list-item]

    for i, (identifier, raw_sequence) in enumerate(records):
        seq = features.clean_sequence(raw_sequence)
        problem = features.validate_sequence(seq)
        if problem is not None:
            results[i] = PredictionResult(identifier, raw_sequence, None, "error", problem)
            continue
        scorable.append(i)
        cleaned.append(seq)

    if cleaned:
        matrix = features.build_feature_matrix(cleaned, bundle.columns)
        probabilities = np.asarray(bundle.estimator.predict_proba(matrix))[:, 1]
        for pos, i in enumerate(scorable):
            probability = float(probabilities[pos])
            label = "active" if probability >= threshold else "inactive"
            results[i] = PredictionResult(records[i][0], records[i][1], probability, label)

    return results  # type: ignore[return-value]


def predict_regression(
    records: Sequence[Tuple[str, str]],
    bundle: RegressionModelBundle,
) -> List[RegressionPredictionResult]:
    """
    Scores `records` against one organism-metric-unit XGBoost regression model, returning both
    the raw predicted concentration in ``bundle.unit`` and molar potency (``-log10[M]``), plus
    standardized k-NN Domain of Applicability metrics.
    """
    scorable: List[int] = []
    cleaned: List[str] = []
    results: List[RegressionPredictionResult] = [None] * len(records)  # type: ignore[list-item]

    for i, (identifier, raw_sequence) in enumerate(records):
        seq = features.clean_sequence(raw_sequence)
        problem = features.validate_sequence(seq)
        if problem is not None:
            results[i] = RegressionPredictionResult(
                identifier=identifier,
                sequence=raw_sequence,
                raw_value=None,
                unit=bundle.unit,
                potency=None,
                potency_note="error",
                neg_log10_value=None,
                error=problem,
            )
            continue
        scorable.append(i)
        cleaned.append(seq)

    if cleaned:
        matrix = features.build_feature_matrix(cleaned, bundle.columns)
        preds = np.asarray(bundle.estimator.predict(matrix), dtype=float).ravel()
        ad_flags, ad_dists, ad_thresh = _evaluate_applicability_domain(matrix, bundle)
        for pos, i in enumerate(scorable):
            neg_log10 = float(preds[pos])
            raw_val, potency, pot_note = _compute_raw_and_potency(
                neg_log10, bundle.unit, cleaned[pos]
            )
            results[i] = RegressionPredictionResult(
                identifier=records[i][0],
                sequence=records[i][1],
                raw_value=raw_val,
                unit=bundle.unit,
                potency=potency,
                potency_note=pot_note,
                neg_log10_value=neg_log10,
                in_domain=ad_flags[pos],
                ad_distance=ad_dists[pos],
                ad_threshold=ad_thresh,
                error=None,
            )

    return results  # type: ignore[return-value]
