"""Unit tests for Autoencoder score normalization, threshold calibration, and saved artifacts."""

from __future__ import annotations

import json
import numpy as np

from intrusioncopilot.config import settings
from intrusioncopilot.models.autoencoder import (
    calibrate_threshold_on_validation,
    normalize_anomaly_scores,
)


def test_normalize_anomaly_scores_properties() -> None:
    tau = 0.25
    mse = np.array([0.0, 0.25, 0.75, 100.0], dtype=np.float32)
    scores = normalize_anomaly_scores(mse, threshold=tau)
    assert np.isclose(scores[0], 0.0)
    assert np.isclose(scores[1], 0.5)
    assert np.isclose(scores[2], 0.75)
    assert 0.99 < scores[3] < 1.0


def test_threshold_calibration_respects_fpr_cap() -> None:
    rng = np.random.default_rng(42)
    benign_err = rng.uniform(0.01, 0.20, size=500)
    attack_err = rng.uniform(0.30, 1.50, size=200)
    val_mse = np.concatenate([benign_err, attack_err])
    y_val = np.array([0] * 500 + [1] * 200)

    res = calibrate_threshold_on_validation(val_mse, y_val, max_fpr=0.10)
    assert res["validation_metrics_at_chosen_threshold"]["val_fpr"] <= 0.10
    assert res["validation_metrics_at_chosen_threshold"]["val_f1"] > 0.95


def test_autoencoder_artifacts_and_reports_exist() -> None:
    for ds in ("unsw_nb15", "cicids2017"):
        model_dir = settings.resolve_path(settings.artifacts_dir) / "models" / ds
        report_path = settings.resolve_path(settings.reports_dir) / "evaluation" / f"{ds}_autoencoder_report.json"

        assert (model_dir / "autoencoder.keras").exists(), f"Missing {ds} autoencoder.keras"
        assert (model_dir / "autoencoder_meta.json").exists(), f"Missing {ds} autoencoder_meta.json"
        assert report_path.exists(), f"Missing {ds} autoencoder report"

        meta = json.loads((model_dir / "autoencoder_meta.json").read_text(encoding="utf-8"))
        assert meta["threshold_mse"] > 0.0
        assert 0.0 <= meta["test_roc_auc"] <= 1.0