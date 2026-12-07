"""
Distance-weighted, uncertainty-gated ESM-2 kNN models and Applicability Domain analysis
for ``sample-amp-pred``.

Models are loaded from the bundled ``data/knn/`` artifacts (``esm2_knn_index.npz``,
``esm2_knn_meta.json``, and ``knn_manifest.json``), reproducing sAMPle's 40% CD-HIT calibrated
kNN predictor and Applicability Domain gating offline without depending on the ``sample`` codebase.
"""
from __future__ import annotations

import importlib.resources
import io
import json
import math
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import features

KNN_PACKAGE = "sample_amp_pred.data.knn"
KNN_MANIFEST_FILE = "knn_manifest.json"
KNN_INDEX_FILE = "esm2_knn_index.npz"
KNN_META_FILE = "esm2_knn_meta.json"
ESM2_MODEL_NAME = "facebook/esm2_t6_8M_UR50D"

DEFAULT_K = 15
DEFAULT_TAU = 0.05
DEFAULT_MIN_SIM = 0.70

DEFAULT_BINARY_GATE: Dict[str, float] = {
    "min_prob": 0.75,
    "min_lcb95": 0.55,
    "min_mean_sim": 0.85,
    "min_support_neff": 2.5,
}

DEFAULT_POTENCY_GATE: Dict[str, float] = {
    "min_mean_sim": 0.86,
    "min_neff": 3.0,
    "max_sigma": 0.80,
    "conformal_q90": 1.65,
    "sigma_floor": 0.15,
}

_INDEX_LOCK = threading.Lock()
_CACHED_INDEX: Optional[Dict[str, Any]] = None
_ESM_LOCK = threading.Lock()
_ESM_TOKENIZER: Any = None
_ESM_MODEL: Any = None
_ESM_DEVICE: Any = None


@dataclass(frozen=True)
class KnnClassificationResult:
    identifier: str
    sequence: str
    probability: Optional[float]
    lcb95: Optional[float]
    prediction: str
    trust_tier: str
    in_domain: Optional[bool]
    max_similarity: Optional[float]
    mean_similarity: Optional[float]
    n_eff_neighbors: Optional[float]
    epistemic_uncertainty: Optional[float]
    supporting_neighbors: Optional[int]
    abstained_reason: Optional[str] = None
    top_neighbors: str = ""
    error: Optional[str] = None


@dataclass(frozen=True)
class KnnPotencyResult:
    identifier: str
    sequence: str
    predicted_uM: Optional[float]
    pi90_uM_low: Optional[float]
    pi90_uM_high: Optional[float]
    potency_neg_log10_M: Optional[float]
    pi90_potency_low: Optional[float]
    pi90_potency_high: Optional[float]
    uncertainty_sigma: Optional[float]
    prediction: str
    trust_tier: str
    in_domain: Optional[bool]
    max_similarity: Optional[float]
    mean_similarity: Optional[float]
    n_eff_neighbors: Optional[float]
    epistemic_uncertainty: Optional[float]
    supporting_neighbors: Optional[int]
    abstained_reason: Optional[str] = None
    top_neighbors: str = ""
    error: Optional[str] = None


def wilson_lcb(p: float, n_eff: float, z: float = 1.96) -> float:
    """Conservative Wilson score lower confidence bound parameterized by Kish's ``n_eff``."""
    if n_eff <= 0.0 or p <= 0.0:
        return 0.0
    p_c = min(1.0, max(0.0, float(p)))
    z2 = z * z
    denom = 1.0 + z2 / n_eff
    center = p_c + z2 / (2.0 * n_eff)
    margin = z * math.sqrt((p_c * (1.0 - p_c) + z2 / (4.0 * n_eff)) / n_eff)
    return max(0.0, (center - margin) / denom)


def distance_weights(similarities: np.ndarray, tau: float = DEFAULT_TAU) -> np.ndarray:
    """Smooth exponential weights ``w_i = exp(-(1 - s_i) / tau)`` from cosine similarities."""
    dists = np.maximum(0.0, 1.0 - np.asarray(similarities, dtype=np.float64))
    return np.exp(-dists / max(1e-4, float(tau)))


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish's effective sample size ``(sum w)^2 / sum(w^2)``."""
    w = np.asarray(weights, dtype=np.float64)
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    if s1 <= 0.0 or s2 <= 0.0:
        return 0.0
    return (s1 * s1) / s2


def potency_to_uM(potency_neg_log10_M: float) -> float:
    """Converts ``-log10[M]`` molar potency to micromolar (uM) concentration."""
    return float(10.0 ** (6.0 - float(potency_neg_log10_M)))


def _load_manifest() -> Dict[str, Any]:
    res = importlib.resources.files(KNN_PACKAGE).joinpath(KNN_MANIFEST_FILE)
    if not res.is_file():
        return {}
    return json.loads(res.read_text(encoding="utf-8"))


def list_knn_models() -> List[Dict[str, Any]]:
    """Returns metadata for every bundled 40% CD-HIT calibrated ESM-2 kNN model."""
    payload = _load_manifest()
    models = payload.get("models")
    return list(models) if isinstance(models, list) else []


def resolve_knn_model(model_selector: str) -> Optional[Dict[str, Any]]:
    """
    Finds a bundled kNN model by ``model_key`` (e.g. ``knn_antibacterial`` or
    ``knn_escherichia_coli__mic``) or full ``model_id``.
    """
    needle = str(model_selector or "").strip().lower()
    if not needle:
        return None
    for entry in list_knn_models():
        if (
            str(entry.get("model_key", "")).lower() == needle
            or str(entry.get("model_id", "")).lower() == needle
        ):
            return entry
    return None


def load_knn_index(force_reload: bool = False) -> Dict[str, Any]:
    """Loads and caches the bundled exact cosine-kNN index and calibration gates."""
    global _CACHED_INDEX
    if _CACHED_INDEX is not None and not force_reload:
        return _CACHED_INDEX
    with _INDEX_LOCK:
        if _CACHED_INDEX is not None and not force_reload:
            return _CACHED_INDEX
        pkg = importlib.resources.files(KNN_PACKAGE)
        idx_res = pkg.joinpath(KNN_INDEX_FILE)
        meta_res = pkg.joinpath(KNN_META_FILE)
        if not idx_res.is_file() or not meta_res.is_file():
            raise FileNotFoundError(
                "Bundled ESM-2 kNN index files are missing from sample_amp_pred.data.knn."
            )
        npz = np.load(io.BytesIO(idx_res.read_bytes()))
        meta = json.loads(meta_res.read_text(encoding="utf-8"))
        manifest = _load_manifest()
        _CACHED_INDEX = {
            "embeddings": np.asarray(npz["embeddings"], dtype=np.float32),
            "class_matrix": np.asarray(npz["class_matrix"], dtype=np.uint8),
            "target_matrix": np.asarray(npz["target_matrix"], dtype=np.uint8),
            "potency_matrix": np.asarray(npz["potency_matrix"], dtype=np.float32),
            "entry_ids": meta["entry_ids"],
            "names": meta["names"],
            "activity_classes": meta["activity_classes"],
            "canonical_targets": meta["canonical_targets"],
            "potency_endpoints": meta["potency_endpoints"],
            "calibration": {
                "config": manifest.get("config") or {"k": DEFAULT_K, "tau": DEFAULT_TAU, "min_sim": DEFAULT_MIN_SIM},
                "activity_class_gates": manifest.get("activity_class_gates") or {},
                "target_gates": manifest.get("target_gates") or {},
                "potency_gates": manifest.get("potency_gates") or {},
            },
        }
        return _CACHED_INDEX


def compute_esm2_embeddings(sequences: Sequence[str], batch_size: int = 32) -> np.ndarray:
    """
    Computes 320-D mean-pooled ESM-2 embeddings (``facebook/esm2_t6_8M_UR50D``) matching
    sAMPle's ``sample.esm_enrichment.compute_esm2_embeddings`` exactly.
    """
    global _ESM_TOKENIZER, _ESM_MODEL, _ESM_DEVICE
    if not sequences:
        return np.zeros((0, 320), dtype=np.float32)

    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "ESM-2 kNN models require 'torch' and 'transformers'. "
            "Install them with: pip install torch transformers"
        ) from exc

    with _ESM_LOCK:
        if _ESM_MODEL is None:
            _ESM_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            _ESM_TOKENIZER = AutoTokenizer.from_pretrained(ESM2_MODEL_NAME)
            try:
                from transformers import EsmModel

                _ESM_MODEL = EsmModel.from_pretrained(ESM2_MODEL_NAME).to(_ESM_DEVICE)
            except Exception:
                _ESM_MODEL = AutoModel.from_pretrained(ESM2_MODEL_NAME).to(_ESM_DEVICE)
            _ESM_MODEL.eval()

    clean = [str(s).strip().upper() for s in sequences]
    chunks: List[np.ndarray] = []
    for start in range(0, len(clean), batch_size):
        batch = clean[start:start + batch_size]
        inputs = _ESM_TOKENIZER(
            batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(_ESM_DEVICE)
        with torch.no_grad():
            outputs = _ESM_MODEL(**inputs)
            chunks.append(outputs.last_hidden_state.mean(dim=1).cpu().numpy())
    return np.vstack(chunks).astype(np.float32)


def _search_neighbors(
    sequences: Sequence[str],
    idx_data: Dict[str, Any],
    embedder: Callable[[Sequence[str]], np.ndarray],
) -> List[Tuple[np.ndarray, np.ndarray]]:
    calib_k = int(((idx_data.get("calibration") or {}).get("config") or {}).get("k", DEFAULT_K))
    k_eff = max(1, min(calib_k, len(idx_data["entry_ids"])))

    q_emb = np.asarray(embedder(list(sequences)), dtype=np.float32)
    q_norms = np.linalg.norm(q_emb, axis=1, keepdims=True)
    q_mat = q_emb / np.maximum(q_norms, 1e-8)

    sim_mat = q_mat @ idx_data["embeddings"].T
    neighbors: List[Tuple[np.ndarray, np.ndarray]] = []
    for row_idx in range(sim_mat.shape[0]):
        sims_row = sim_mat[row_idx]
        if k_eff < sims_row.shape[0]:
            part = np.argpartition(sims_row, -k_eff)[-k_eff:]
            order = part[np.argsort(sims_row[part])[::-1]]
        else:
            order = np.argsort(sims_row)[::-1]
        neighbors.append((order, sims_row[order]))
    return neighbors


def _format_top_neighbors(
    neighbor_indices: np.ndarray,
    neighbor_sims: np.ndarray,
    idx_data: Dict[str, Any],
    limit: int = 5,
) -> str:
    entry_ids = idx_data["entry_ids"]
    parts = [f"{entry_ids[int(idx)]} ({float(sim):.3f})" for idx, sim in zip(neighbor_indices[:limit], neighbor_sims[:limit])]
    return "; ".join(parts)


def _prepare_scorable(
    records: Sequence[Tuple[str, str]],
) -> Tuple[List[int], List[str], List[Optional[str]]]:
    scorable: List[int] = []
    cleaned: List[str] = []
    errors: List[Optional[str]] = [None] * len(records)
    for i, (_, raw_seq) in enumerate(records):
        seq = features.clean_sequence(raw_seq)
        problem = features.validate_sequence(seq)
        if problem is not None:
            errors[i] = problem
        else:
            scorable.append(i)
            cleaned.append(seq)
    return scorable, cleaned, errors


def predict_knn_classification(
    records: Sequence[Tuple[str, str]],
    model_entry: Dict[str, Any],
    *,
    index: Optional[Dict[str, Any]] = None,
    embedder: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
) -> List[KnnClassificationResult]:
    """
    Scores sequences with one calibrated ESM-2 kNN binary classifier (activity class or
    biological target), including cosine-neighborhood Applicability Domain analysis.
    """
    scorable, cleaned, errors = _prepare_scorable(records)
    results: List[Optional[KnnClassificationResult]] = [None] * len(records)
    for i, err in enumerate(errors):
        if err is not None:
            results[i] = KnnClassificationResult(
                identifier=records[i][0],
                sequence=records[i][1],
                probability=None,
                lcb95=None,
                prediction="error",
                trust_tier="error",
                in_domain=None,
                max_similarity=None,
                mean_similarity=None,
                n_eff_neighbors=None,
                epistemic_uncertainty=None,
                supporting_neighbors=None,
                error=err,
            )

    if not cleaned:
        return results  # type: ignore[return-value]

    idx_data = index if index is not None else load_knn_index()
    calib = idx_data.get("calibration") or {}
    cfg = calib.get("config") or {}
    tau = float(cfg.get("tau", DEFAULT_TAU))
    min_sim = float(cfg.get("min_sim", DEFAULT_MIN_SIM))

    kind = model_entry["knn_kind"]
    endpoint = model_entry["knn_endpoint"]
    if kind == "activity_class":
        names = idx_data["activity_classes"]
        mat = idx_data["class_matrix"]
        gate = (calib.get("activity_class_gates") or {}).get(endpoint, DEFAULT_BINARY_GATE)
    elif kind == "biological_target":
        names = idx_data["canonical_targets"]
        mat = idx_data["target_matrix"]
        gate = (calib.get("target_gates") or {}).get(endpoint, DEFAULT_BINARY_GATE)
    else:
        raise ValueError(f"Model {model_entry.get('model_key')} is not a kNN classifier.")

    if endpoint not in names:
        raise ValueError(f"Endpoint {endpoint!r} not found in kNN index.")
    col_idx = names.index(endpoint)
    y_col = mat[:, col_idx]

    min_prob = float(gate.get("min_prob", DEFAULT_BINARY_GATE["min_prob"]))
    min_lcb95 = float(gate.get("min_lcb95", DEFAULT_BINARY_GATE["min_lcb95"]))
    min_mean_sim = float(gate.get("min_mean_sim", DEFAULT_BINARY_GATE["min_mean_sim"]))
    min_support_neff = float(gate.get("min_support_neff", DEFAULT_BINARY_GATE["min_support_neff"]))

    neighbors = _search_neighbors(cleaned, idx_data, embedder or compute_esm2_embeddings)
    for pos, i in enumerate(scorable):
        order, sims_raw = neighbors[pos]
        sims_all = np.clip(np.asarray(sims_raw, dtype=np.float64), -1.0, 1.0)
        idxs_all = np.asarray(order, dtype=np.int64)
        top_nbr_txt = _format_top_neighbors(idxs_all, sims_all, idx_data)
        max_sim_all = round(float(sims_all[0]), 4) if len(sims_all) else 0.0

        keep = sims_all >= min_sim
        if not np.any(keep):
            results[i] = KnnClassificationResult(
                identifier=records[i][0],
                sequence=records[i][1],
                probability=None,
                lcb95=None,
                prediction="abstained",
                trust_tier="out_of_domain",
                in_domain=False,
                max_similarity=max_sim_all,
                mean_similarity=0.0,
                n_eff_neighbors=0.0,
                epistemic_uncertainty=1.0,
                supporting_neighbors=0,
                abstained_reason=(
                    f"Nearest curated peptide similarity ({max_sim_all:.3f}) is below the "
                    f"in-domain threshold ({min_sim:.2f})."
                ),
                top_neighbors=top_nbr_txt,
            )
            continue

        idxs = idxs_all[keep]
        sims = sims_all[keep]
        weights = distance_weights(sims, tau=tau)
        w_sum = float(np.sum(weights))
        n_eff = effective_sample_size(weights)
        mean_sim = float(np.sum(weights * sims) / w_sum)
        max_sim = float(np.max(sims))
        epistemic_unc = round(float(max(0.0, 1.0 - mean_sim)), 4)

        y = y_col[idxs].astype(np.float64)
        pos_mask = y > 0.5
        has_pos = bool(np.any(pos_mask))
        if has_pos:
            w_pos = weights[pos_mask]
            p_hat = float(np.sum(w_pos) / w_sum)
            pos_neff = effective_sample_size(w_pos)
            pos_mean_sim = float(np.sum(w_pos * sims[pos_mask]) / np.sum(w_pos))
        else:
            p_hat = 0.0
            pos_neff = 0.0
            pos_mean_sim = 0.0

        lcb = wilson_lcb(p_hat, n_eff)
        neg_lcb = wilson_lcb(1.0 - p_hat, n_eff)

        passes_pos = bool(
            has_pos
            and p_hat >= min_prob
            and lcb >= min_lcb95
            and pos_mean_sim >= min_mean_sim
            and pos_neff >= min_support_neff
        )
        in_cal_domain = bool(mean_sim >= min_mean_sim and n_eff >= min_support_neff)
        passes_neg = bool(in_cal_domain and p_hat < 0.5 and neg_lcb >= min_lcb95)

        if passes_pos:
            pred_label = "active"
            in_domain = True
            trust_tier = "high_trust" if (mean_sim >= 0.90 and n_eff >= 4.0) else "strong_support"
            abstained_reason = None
        elif passes_neg:
            pred_label = "inactive"
            in_domain = True
            trust_tier = "high_trust" if (mean_sim >= 0.90 and n_eff >= 4.0) else "strong_support"
            abstained_reason = None
        else:
            pred_label = "abstained"
            in_domain = in_cal_domain
            trust_tier = "abstained_low_support"
            if not in_cal_domain:
                abstained_reason = (
                    f"Neighbor support below calibrated domain gates "
                    f"(mean_sim={mean_sim:.3f} vs {min_mean_sim:.2f}, N_eff={n_eff:.2f} vs {min_support_neff:.1f})."
                )
            else:
                abstained_reason = (
                    f"Neighbor consensus (prob={p_hat:.3f}, LCB95={lcb:.3f}) "
                    f"did not clear calibrated confidence gate."
                )

        results[i] = KnnClassificationResult(
            identifier=records[i][0],
            sequence=records[i][1],
            probability=round(p_hat, 4),
            lcb95=round(lcb, 4),
            prediction=pred_label,
            trust_tier=trust_tier,
            in_domain=in_domain,
            max_similarity=round(max_sim, 4),
            mean_similarity=round(mean_sim, 4),
            n_eff_neighbors=round(n_eff, 2),
            epistemic_uncertainty=epistemic_unc,
            supporting_neighbors=int(np.sum(pos_mask)),
            abstained_reason=abstained_reason,
            top_neighbors=top_nbr_txt,
        )

    return results  # type: ignore[return-value]


def predict_knn_potency(
    records: Sequence[Tuple[str, str]],
    model_entry: Dict[str, Any],
    *,
    index: Optional[Dict[str, Any]] = None,
    embedder: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
) -> List[KnnPotencyResult]:
    """
    Scores sequences with one calibrated ESM-2 kNN quantitative potency regressor
    (``-log10[M]`` and ``uM`` with 90% split-conformal prediction intervals) plus
    cosine-neighborhood Applicability Domain analysis.
    """
    scorable, cleaned, errors = _prepare_scorable(records)
    results: List[Optional[KnnPotencyResult]] = [None] * len(records)
    for i, err in enumerate(errors):
        if err is not None:
            results[i] = KnnPotencyResult(
                identifier=records[i][0],
                sequence=records[i][1],
                predicted_uM=None,
                pi90_uM_low=None,
                pi90_uM_high=None,
                potency_neg_log10_M=None,
                pi90_potency_low=None,
                pi90_potency_high=None,
                uncertainty_sigma=None,
                prediction="error",
                trust_tier="error",
                in_domain=None,
                max_similarity=None,
                mean_similarity=None,
                n_eff_neighbors=None,
                epistemic_uncertainty=None,
                supporting_neighbors=None,
                error=err,
            )

    if not cleaned:
        return results  # type: ignore[return-value]

    idx_data = index if index is not None else load_knn_index()
    calib = idx_data.get("calibration") or {}
    cfg = calib.get("config") or {}
    tau = float(cfg.get("tau", DEFAULT_TAU))
    min_sim = float(cfg.get("min_sim", DEFAULT_MIN_SIM))

    endpoint = model_entry["knn_endpoint"]
    endpoints = idx_data["potency_endpoints"]
    if endpoint not in endpoints:
        raise ValueError(f"Potency endpoint {endpoint!r} not found in kNN index.")
    col_idx = endpoints.index(endpoint)
    pot_col = idx_data["potency_matrix"][:, col_idx]
    gate = (calib.get("potency_gates") or {}).get(endpoint, DEFAULT_POTENCY_GATE)

    min_mean_sim = float(gate.get("min_mean_sim", DEFAULT_POTENCY_GATE["min_mean_sim"]))
    min_neff = float(gate.get("min_neff", DEFAULT_POTENCY_GATE["min_neff"]))
    max_sigma = float(gate.get("max_sigma", DEFAULT_POTENCY_GATE["max_sigma"]))
    q90 = float(gate.get("conformal_q90", DEFAULT_POTENCY_GATE["conformal_q90"]))
    sigma_floor = float(gate.get("sigma_floor", DEFAULT_POTENCY_GATE["sigma_floor"]))

    neighbors = _search_neighbors(cleaned, idx_data, embedder or compute_esm2_embeddings)
    for pos, i in enumerate(scorable):
        order, sims_raw = neighbors[pos]
        sims_all = np.clip(np.asarray(sims_raw, dtype=np.float64), -1.0, 1.0)
        idxs_all = np.asarray(order, dtype=np.int64)
        top_nbr_txt = _format_top_neighbors(idxs_all, sims_all, idx_data)
        max_sim_all = round(float(sims_all[0]), 4) if len(sims_all) else 0.0

        keep = sims_all >= min_sim
        if not np.any(keep):
            results[i] = KnnPotencyResult(
                identifier=records[i][0],
                sequence=records[i][1],
                predicted_uM=None,
                pi90_uM_low=None,
                pi90_uM_high=None,
                potency_neg_log10_M=None,
                pi90_potency_low=None,
                pi90_potency_high=None,
                uncertainty_sigma=None,
                prediction="abstained",
                trust_tier="out_of_domain",
                in_domain=False,
                max_similarity=max_sim_all,
                mean_similarity=0.0,
                n_eff_neighbors=0.0,
                epistemic_uncertainty=1.0,
                supporting_neighbors=0,
                abstained_reason=(
                    f"Nearest curated peptide similarity ({max_sim_all:.3f}) is below the "
                    f"in-domain threshold ({min_sim:.2f})."
                ),
                top_neighbors=top_nbr_txt,
            )
            continue

        idxs = idxs_all[keep]
        sims = sims_all[keep]
        weights = distance_weights(sims, tau=tau)
        n_eff_all = effective_sample_size(weights)
        mean_sim_all = float(np.sum(weights * sims) / float(np.sum(weights)))
        max_sim = float(np.max(sims))

        vals = pot_col[idxs].astype(np.float64)
        measured = np.isfinite(vals)
        n_meas = int(np.sum(measured))
        if n_meas < 2:
            results[i] = KnnPotencyResult(
                identifier=records[i][0],
                sequence=records[i][1],
                predicted_uM=None,
                pi90_uM_low=None,
                pi90_uM_high=None,
                potency_neg_log10_M=None,
                pi90_potency_low=None,
                pi90_potency_high=None,
                uncertainty_sigma=None,
                prediction="abstained",
                trust_tier="abstained_low_support",
                in_domain=False,
                max_similarity=round(max_sim, 4),
                mean_similarity=round(mean_sim_all, 4),
                n_eff_neighbors=round(n_eff_all, 2),
                epistemic_uncertainty=round(float(max(0.0, 1.0 - mean_sim_all)), 4),
                supporting_neighbors=n_meas,
                abstained_reason="Fewer than 2 in-domain neighbors have measured potency for this endpoint.",
                top_neighbors=top_nbr_txt,
            )
            continue

        w_m = weights[measured]
        v_m = vals[measured]
        s_m = sims[measured]
        wm_sum = float(np.sum(w_m))
        m_neff = effective_sample_size(w_m)
        m_sim = float(np.sum(w_m * s_m) / wm_sum)
        y_hat = float(np.sum(w_m * v_m) / wm_sum)
        w_var = float(np.sum(w_m * ((v_m - y_hat) ** 2)) / wm_sum)
        sigma = math.sqrt(max(0.0, w_var) + sigma_floor * sigma_floor)
        half_width = q90 * sigma
        passes_gate = bool(m_sim >= min_mean_sim and m_neff >= min_neff and sigma <= max_sigma)

        if not passes_gate:
            results[i] = KnnPotencyResult(
                identifier=records[i][0],
                sequence=records[i][1],
                predicted_uM=None,
                pi90_uM_low=None,
                pi90_uM_high=None,
                potency_neg_log10_M=None,
                pi90_potency_low=None,
                pi90_potency_high=None,
                uncertainty_sigma=round(sigma, 3),
                prediction="abstained",
                trust_tier="abstained_low_support",
                in_domain=False,
                max_similarity=round(max_sim, 4),
                mean_similarity=round(m_sim, 4),
                n_eff_neighbors=round(m_neff, 2),
                epistemic_uncertainty=round(float(max(0.0, 1.0 - m_sim)), 4),
                supporting_neighbors=n_meas,
                abstained_reason=(
                    f"Neighbor support below calibrated potency gates "
                    f"(mean_sim={m_sim:.3f} vs {min_mean_sim:.2f}, N_eff={m_neff:.2f} vs {min_neff:.1f}, "
                    f"sigma={sigma:.2f} vs {max_sigma:.2f})."
                ),
                top_neighbors=top_nbr_txt,
            )
            continue

        pi_low = y_hat - half_width
        pi_high = y_hat + half_width
        trust_tier = "high_trust" if (m_sim >= 0.92 and sigma <= 0.45) else "strong_support"
        results[i] = KnnPotencyResult(
            identifier=records[i][0],
            sequence=records[i][1],
            predicted_uM=round(potency_to_uM(y_hat), 3),
            pi90_uM_low=round(potency_to_uM(pi_high), 3),
            pi90_uM_high=round(potency_to_uM(pi_low), 3),
            potency_neg_log10_M=round(y_hat, 3),
            pi90_potency_low=round(pi_low, 3),
            pi90_potency_high=round(pi_high, 3),
            uncertainty_sigma=round(sigma, 3),
            prediction="predicted",
            trust_tier=trust_tier,
            in_domain=True,
            max_similarity=round(max_sim, 4),
            mean_similarity=round(m_sim, 4),
            n_eff_neighbors=round(m_neff, 2),
            epistemic_uncertainty=round(float(max(0.0, 1.0 - m_sim)), 4),
            supporting_neighbors=n_meas,
            abstained_reason=None,
            top_neighbors=top_nbr_txt,
        )

    return results  # type: ignore[return-value]
