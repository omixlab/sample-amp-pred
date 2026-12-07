import csv
import json

import pytest

from sample_amp_pred.cli import main

FASTA = ">good_one\nGIGKFLHSAKKFGKAFVGEIMNS\n>bad_one\nXJZ\n"


@pytest.fixture
def fasta_file(tmp_path):
    path = tmp_path / "in.fasta"
    path.write_text(FASTA)
    return path


def test_cli_writes_csv_with_header(tmp_path, fasta_file):
    out = tmp_path / "out.csv"
    assert main(["-i", str(fasta_file), "-o", str(out), "-f", "csv"]) == 0
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 2
    assert rows[0]["id"] == "good_one"
    assert rows[0]["error"] == ""
    assert float(rows[0]["probability"]) > 0
    assert rows[1]["id"] == "bad_one"
    assert rows[1]["prediction"] == "error"


def test_cli_infers_format_from_extension(tmp_path, fasta_file):
    out = tmp_path / "out.json"
    assert main(["-i", str(fasta_file), "-o", str(out)]) == 0
    data = json.loads(out.read_text())
    assert len(data) == 2


def test_cli_threshold_flag_changes_prediction(tmp_path, fasta_file):
    out_low = tmp_path / "low.csv"
    out_high = tmp_path / "high.csv"
    main(["-i", str(fasta_file), "-o", str(out_low), "-t", "0.0"])
    main(["-i", str(fasta_file), "-o", str(out_high), "-t", "1.0"])
    low_rows = list(csv.DictReader(out_low.open()))
    high_rows = list(csv.DictReader(out_high.open()))
    assert low_rows[0]["prediction"] == "active"
    assert high_rows[0]["prediction"] == "inactive"


def test_cli_missing_input_file_exits_nonzero(tmp_path):
    out = tmp_path / "out.csv"
    assert main(["-i", str(tmp_path / "does_not_exist.fasta"), "-o", str(out)]) != 0


def test_cli_rejects_invalid_threshold(fasta_file, tmp_path, capsys):
    out = tmp_path / "out.csv"
    with pytest.raises(SystemExit):
        main(["-i", str(fasta_file), "-o", str(out), "-t", "1.5"])


def test_cli_list_models_succeeds(capsys):
    assert main(["--list-models"]) == 0
    captured = capsys.readouterr()
    assert "general_antibacterial" in captured.out


def test_cli_regression_prediction_outputs_raw_value_potency_and_ad(tmp_path, fasta_file, monkeypatch):
    import numpy as np
    from sklearn.impute import SimpleImputer
    from sklearn.neighbors import NearestNeighbors
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from sample_amp_pred import cli, model

    class _StubReg:
        def predict(self, X):
            return np.full(len(X), -0.60206, dtype=float)  # 4.0 uM

    rng = np.random.default_rng(0)
    X_train = rng.normal(0.0, 1.0, size=(20, 2))
    scaler = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    Xs = scaler.fit_transform(X_train)
    nn = NearestNeighbors(n_neighbors=6).fit(Xs)
    dists, _ = nn.kneighbors(Xs)
    own = dists[:, 1:].mean(axis=1)
    ad = {
        "index": nn,
        "k": 5,
        "threshold": float(own.mean() + 3.0 * own.std()),
        "training_mean_distance": float(own.mean()),
        "training_std_distance": float(own.std()),
    }
    bundle = model.RegressionModelBundle(
        estimator=_StubReg(),
        columns=("aa_freq_A", "aa_freq_K"),
        model_key="escherichia_coli__mic__um",
        model_id="organism_regression/escherichia_coli/mic__um/regression/xgb_default",
        target="Escherichia coli",
        metric="MIC",
        unit="uM",
        target_scale="-log10(uM)",
        holdout_metrics={"r2": 0.61, "spearman_r": 0.78},
        scaler=scaler,
        applicability_domain=ad,
    )
    monkeypatch.setattr(cli, "load_regression_model", lambda name: bundle)

    out = tmp_path / "potency.csv"
    assert main(["-m", "escherichia_coli__mic__um", "-i", str(fasta_file), "-o", str(out)]) == 0
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 2
    assert float(rows[0]["raw_value"]) == pytest.approx(4.0, rel=1e-4)
    assert rows[0]["unit"] == "uM"
    assert float(rows[0]["potency_neg_log10_M"]) == pytest.approx(5.39794, rel=1e-4)
    assert rows[0]["in_domain"] in ("True", "False")
    assert float(rows[0]["ad_distance"]) >= 0.0
    assert float(rows[0]["ad_threshold"]) > 0.0
    assert rows[1]["error"] != ""
