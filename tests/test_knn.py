import csv
import json
from typing import Any, Dict

import numpy as np
import pytest

from sample_amp_pred import cli, knn


def _synthetic_knn_index() -> Dict[str, Any]:
    dim = 16
    base = np.zeros(dim, dtype=np.float32)
    base[0] = 1.0

    embs = []
    class_mat = []
    target_mat = []
    pot_mat = []
    entry_ids = []
    names = []

    for i in range(6):
        v = base.copy()
        v[1 + (i % 5)] = 0.12
        v /= np.linalg.norm(v)
        embs.append(v)
        class_mat.append([1, 0, 0, 0, 0])
        target_mat.append([1, 0])
        pot_mat.append([5.9 + 0.05 * i])
        entry_ids.append(f"SAMPLE_POS_{i}")
        names.append(f"Magainin-{i}")

    for i in range(6):
        v = np.zeros(dim, dtype=np.float32)
        v[10] = 1.0
        v[11 + (i % 4)] = 0.12
        v /= np.linalg.norm(v)
        embs.append(v)
        class_mat.append([0, 1, 0, 0, 0])
        target_mat.append([0, 1])
        pot_mat.append([np.nan])
        entry_ids.append(f"SAMPLE_NEG_{i}")
        names.append(f"Other-{i}")

    return {
        "embeddings": np.stack(embs, axis=0),
        "class_matrix": np.array(class_mat, dtype=np.uint8),
        "target_matrix": np.array(target_mat, dtype=np.uint8),
        "potency_matrix": np.array(pot_mat, dtype=np.float32),
        "entry_ids": entry_ids,
        "names": names,
        "activity_classes": ["antibacterial", "antifungal", "anticancer", "antiviral", "antiparasitic"],
        "canonical_targets": ["Escherichia coli", "Candida albicans"],
        "potency_endpoints": ["Escherichia coli::MIC"],
        "calibration": {
            "config": {"k": 10, "tau": 0.05, "min_sim": 0.70},
            "activity_class_gates": {
                "antibacterial": {"min_prob": 0.75, "min_lcb95": 0.50, "min_mean_sim": 0.85, "min_support_neff": 2.5},
            },
            "target_gates": {
                "Escherichia coli": {"min_prob": 0.75, "min_lcb95": 0.50, "min_mean_sim": 0.85, "min_support_neff": 2.5},
            },
            "potency_gates": {
                "Escherichia coli::MIC": {"min_mean_sim": 0.88, "min_neff": 2.5, "max_sigma": 0.65, "conformal_q90": 1.65, "sigma_floor": 0.15},
            },
        },
    }


def test_bundled_knn_manifest_and_index_load() -> None:
    models = knn.list_knn_models()
    assert len(models) == 24
    keys = {m["model_key"] for m in models}
    assert "knn_antibacterial" in keys
    assert "knn_escherichia_coli" in keys
    assert "knn_escherichia_coli__mic" in keys

    assert knn.resolve_knn_model("knn_antibacterial") is not None
    assert knn.resolve_knn_model("knn/activity_class/antibacterial/classification/esm2_knn") is not None

    idx = knn.load_knn_index()
    assert idx["embeddings"].shape[1] == 320
    assert len(idx["entry_ids"]) == idx["embeddings"].shape[0]


def test_knn_classification_and_potency_with_applicability_domain() -> None:
    idx = _synthetic_knn_index()

    def fake_embedder(seqs: Any) -> np.ndarray:
        out = []
        for s in seqs:
            if s.startswith("GIGK"):
                out.append(idx["embeddings"][0].copy())
            elif s.startswith("ACDE"):
                out.append(idx["embeddings"][6].copy())
            else:
                v = np.zeros(16, dtype=np.float32)
                v[9] = 1.0
                out.append(v)
        return np.stack(out, axis=0)

    records = [
        ("pos", "GIGKFLHSAKKFGKAFVGEIMNS"),
        ("neg", "ACDEFGHIKLMN"),
        ("ood", "MMMMMMMMMM"),
        ("bad", "XJZ"),
    ]

    cls_entry = {"model_key": "knn_antibacterial", "knn_kind": "activity_class", "knn_endpoint": "antibacterial"}
    cls_res = knn.predict_knn_classification(records, cls_entry, index=idx, embedder=fake_embedder)
    assert cls_res[0].prediction == "active"
    assert cls_res[0].in_domain is True
    assert cls_res[0].lcb95 is not None and cls_res[0].lcb95 > 0.5
    assert cls_res[0].max_similarity == pytest.approx(1.0)
    assert cls_res[0].epistemic_uncertainty is not None

    assert cls_res[1].prediction == "inactive"
    assert cls_res[1].in_domain is True
    assert cls_res[1].probability == pytest.approx(0.0)

    assert cls_res[2].prediction == "abstained"
    assert cls_res[2].in_domain is False
    assert cls_res[2].trust_tier == "out_of_domain"
    assert cls_res[2].abstained_reason

    assert cls_res[3].prediction == "error"
    assert cls_res[3].error is not None

    pot_entry = {"model_key": "knn_escherichia_coli__mic", "knn_kind": "quantitative_potency", "knn_endpoint": "Escherichia coli::MIC"}
    pot_res = knn.predict_knn_potency(records, pot_entry, index=idx, embedder=fake_embedder)
    assert pot_res[0].prediction == "predicted"
    assert pot_res[0].in_domain is True
    assert pot_res[0].predicted_uM is not None
    assert pot_res[0].pi90_potency_low < pot_res[0].potency_neg_log10_M < pot_res[0].pi90_potency_high
    assert pot_res[0].uncertainty_sigma is not None

    assert pot_res[2].prediction == "abstained"
    assert pot_res[2].in_domain is False
    assert pot_res[2].potency_neg_log10_M is None

    assert pot_res[3].prediction == "error"
    assert pot_res[3].error is not None


def test_cli_lists_and_runs_knn_models(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    assert cli.main(["--list-models"]) == 0
    listed = capsys.readouterr().out
    assert "knn_antibacterial" in listed
    assert "knn_escherichia_coli__mic" in listed

    idx = _synthetic_knn_index()
    monkeypatch.setattr(knn, "load_knn_index", lambda force_reload=False: idx)
    monkeypatch.setattr(
        knn,
        "compute_esm2_embeddings",
        lambda seqs, batch_size=32: np.stack(
            [
                idx["embeddings"][0].copy() if s.startswith("GIGK") else np.eye(16, dtype=np.float32)[9]
                for s in seqs
            ],
            axis=0,
        ),
    )

    fasta = tmp_path / "peptides.fasta"
    fasta.write_text(">mag\nGIGKFLHSAKK\n>ood\nMMMMMMMMMM\n>bad\nXJZ\n")

    cls_csv = tmp_path / "knn_cls.csv"
    assert cli.main(["-m", "knn_antibacterial", "-i", str(fasta), "-o", str(cls_csv)]) == 0
    cls_rows = list(csv.DictReader(cls_csv.open()))
    assert len(cls_rows) == 3
    assert cls_rows[0]["prediction"] == "active"
    assert cls_rows[0]["in_domain"] == "True"
    assert float(cls_rows[0]["max_similarity"]) > 0.9
    assert cls_rows[1]["prediction"] == "abstained"
    assert cls_rows[1]["in_domain"] == "False"
    assert cls_rows[2]["error"] != ""

    pot_json = tmp_path / "knn_pot.json"
    assert cli.main(["-m", "knn/potency/escherichia_coli/mic/regression/esm2_knn", "-i", str(fasta), "-o", str(pot_json)]) == 0
    pot_rows = json.loads(pot_json.read_text())
    assert len(pot_rows) == 3
    assert pot_rows[0]["prediction"] == "predicted"
    assert pot_rows[0]["in_domain"] is True
    assert pot_rows[0]["pi90_uM_low"] < pot_rows[0]["predicted_uM"] < pot_rows[0]["pi90_uM_high"]
    assert pot_rows[1]["prediction"] == "abstained"
    assert pot_rows[1]["in_domain"] is False
