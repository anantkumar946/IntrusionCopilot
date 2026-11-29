"""TensorFlow/Keras tabular Autoencoder for unsupervised network anomaly detection.

Trained strictly on Benign training traffic, threshold-calibrated on the validation split,
and evaluated on held-out test traffic without leaking test labels.

Run via:
    uv run python -m intrusioncopilot.models.autoencoder --dataset unsw_nb15
    uv run python -m intrusioncopilot.models.autoencoder --dataset cicids2017
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from typing import Any

# Suppress noisy TensorFlow C++ INFO/WARNING logs before importing TensorFlow
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from intrusioncopilot.config import settings
from intrusioncopilot.models.metrics import (
    compute_operational_fpr,
    load_training_config,
    transform_features,
)
from intrusioncopilot.utils.logging import get_logger

logger = get_logger(__name__)


def build_tabular_autoencoder(
    input_dim: int,
    hidden_dims: list[int],
    latent_dim: int,
    dropout: float,
    learning_rate: float,
    name: str = "tabular_autoencoder",
) -> tf.keras.Model:
    """Build a compact symmetric Keras MLP Autoencoder for tabular flow features."""
    inputs = tf.keras.Input(shape=(input_dim,), dtype="float32", name="flow_features")
    x = inputs

    for idx, units in enumerate(hidden_dims):
        x = tf.keras.layers.Dense(units, activation="relu", name=f"enc_dense_{idx}")(x)
        x = tf.keras.layers.BatchNormalization(name=f"enc_bn_{idx}")(x)
        if dropout > 0.0:
            x = tf.keras.layers.Dropout(dropout, name=f"enc_drop_{idx}")(x)

    latent = tf.keras.layers.Dense(latent_dim, activation="relu", name="latent")(x)
    x = latent

    for idx, units in enumerate(reversed(hidden_dims)):
        x = tf.keras.layers.Dense(units, activation="relu", name=f"dec_dense_{idx}")(x)
        x = tf.keras.layers.BatchNormalization(name=f"dec_bn_{idx}")(x)

    outputs = tf.keras.layers.Dense(input_dim, activation="linear", name="reconstruction")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
    )
    return model


def compute_reconstruction_mse(
    model: tf.keras.Model,
    X: np.ndarray,
    batch_size: int = 2048,
) -> np.ndarray:
    """Compute per-sample MSE reconstruction error in memory-safe batches."""
    n = len(X)
    errors = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = X[start:end]
        recon = model(xb, training=False).numpy()
        errors[start:end] = np.mean(np.square(xb - recon), axis=1, dtype=np.float32)
    return errors


def normalize_anomaly_scores(mse: np.ndarray, threshold: float) -> np.ndarray:
    """Map raw MSE to [0, 1) via e / (e + tau) so threshold tau maps exactly to 0.50."""
    tau = max(float(threshold), 1e-12)
    arr = np.maximum(np.asarray(mse, dtype=np.float64), 0.0)
    return (arr / (arr + tau)).astype(np.float32)


def calibrate_threshold_on_validation(
    val_mse: np.ndarray,
    y_val_bin: np.ndarray,
    max_fpr: float = 0.15,
) -> dict[str, Any]:
    """Calibrate anomaly MSE threshold strictly on validation data (never test)."""
    benign_mse = val_mse[y_val_bin == 0]
    p95_benign = float(np.quantile(benign_mse, 0.95))
    p99_benign = float(np.quantile(benign_mse, 0.99))

    candidates = np.unique(
        np.concatenate(
            [
                np.quantile(benign_mse, np.linspace(0.80, 0.995, 80)),
                np.quantile(val_mse, np.linspace(0.50, 0.99, 50)),
            ]
        )
    )

    best_f1 = -1.0
    best_tau = p95_benign
    best_stats: dict[str, float] = {}

    for tau in candidates:
        preds = (val_mse >= tau).astype(np.int32)
        op = compute_operational_fpr(y_val_bin, preds, benign_id=0)
        if op["false_positive_rate"] <= max_fpr:
            f1 = float(f1_score(y_val_bin, preds, zero_division=0))
            if f1 > best_f1:
                best_f1 = f1
                best_tau = float(tau)
                best_stats = {
                    "val_f1": round(f1, 4),
                    "val_precision": round(float(precision_score(y_val_bin, preds, zero_division=0)), 4),
                    "val_recall": round(float(recall_score(y_val_bin, preds, zero_division=0)), 4),
                    "val_fpr": op["false_positive_rate"],
                }

    strategy = f"val_f1_optimal_with_fpr_le_{max_fpr:.2f}"
    if best_f1 < 0.0:
        strategy = "unsupervised_benign_val_p95_fallback"
        best_tau = p95_benign
        preds = (val_mse >= best_tau).astype(np.int32)
        op = compute_operational_fpr(y_val_bin, preds, benign_id=0)
        best_stats = {
            "val_f1": round(float(f1_score(y_val_bin, preds, zero_division=0)), 4),
            "val_precision": round(float(precision_score(y_val_bin, preds, zero_division=0)), 4),
            "val_recall": round(float(recall_score(y_val_bin, preds, zero_division=0)), 4),
            "val_fpr": op["false_positive_rate"],
        }

    return {
        "chosen_threshold": round(best_tau, 6),
        "selection_strategy": strategy,
        "validation_metrics_at_chosen_threshold": best_stats,
        "benign_val_mse_stats": {
            "median": round(float(np.median(benign_mse)), 6),
            "mean": round(float(np.mean(benign_mse)), 6),
            "p95": round(p95_benign, 6),
            "p99": round(p99_benign, 6),
        },
    }


def _evaluate_at_threshold(
    y_true_bin: np.ndarray,
    mse: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    preds = (mse >= threshold).astype(np.int32)
    op = compute_operational_fpr(y_true_bin, preds, benign_id=0)
    return {
        "threshold": round(float(threshold), 6),
        "accuracy": round(float(accuracy_score(y_true_bin, preds)), 4),
        "precision": round(float(precision_score(y_true_bin, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_bin, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_bin, preds, zero_division=0)), 4),
        "operational_fpr": op["false_positive_rate"],
        "operational_fnr": op["false_negative_rate"],
        "confusion": op,
    }


def _benchmark_ae_latency(
    model: tf.keras.Model,
    X_test: np.ndarray,
    single_runs: int = 100,
    batch_size: int = 10000,
) -> dict[str, float]:
    """Benchmark fast single-flow eager call and batch reconstruction latency on CPU."""
    n_single = min(single_runs, len(X_test))
    n_batch = min(batch_size, len(X_test))

    _ = model(X_test[:1], training=False)

    single_ms: list[float] = []
    for i in range(n_single):
        row = X_test[i : i + 1]
        t0 = time.perf_counter()
        recon = model(row, training=False).numpy()
        _ = float(np.mean(np.square(row - recon)))
        single_ms.append((time.perf_counter() - t0) * 1000.0)

    X_batch = X_test[:n_batch]
    t0 = time.perf_counter()
    _ = compute_reconstruction_mse(model, X_batch, batch_size=2048)
    batch_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "single_flow_runs": n_single,
        "single_flow_median_ms": round(float(np.median(single_ms)), 3),
        "single_flow_p95_ms": round(float(np.quantile(single_ms, 0.95)), 3),
        "batch_size": n_batch,
        "batch_total_ms": round(float(batch_ms), 2),
        "ms_per_1000_flows": round(float(batch_ms * 1000.0 / n_batch), 3),
    }


def _render_markdown(report: dict[str, Any]) -> str:
    ds = report["dataset"].upper()
    t_chosen = report["test_metrics"]["at_chosen_threshold"]
    t_p95 = report["test_metrics"]["at_benign_p95_baseline"]
    lat = report["latency"]

    lines = [
        f"# {ds} — Autoencoder Anomaly Detection Report\n",
        f"- **Random Seed:** `{report['random_seed']}` | **Input Dim:** `{report['input_dim']}` | **Latent Dim:** `{report['architecture']['latent_dim']}`",
        f"- **Trained Strictly On Benign Train Rows:** `{report['training']['benign_train_rows_used']:,}` "
        f"(out of `{report['training']['benign_train_rows_total']:,}` available)",
        f"- **Epochs Run:** `{report['training']['epochs_run']}` | **Train Time:** `{report['training']['train_seconds']}s` | "
        f"**Artifact Size:** `{report['artifact_size_mb']} MB`",
        f"- **Score Normalization:** `anomaly_score = mse / (mse + threshold)` (exact threshold maps to `0.50`)\n",
        "## Held-Out Test Performance\n",
        f"- **ROC-AUC:** `{report['test_metrics']['roc_auc']:.4f}`",
        f"- **PR-AUC:** `{report['test_metrics']['pr_auc']:.4f}`",
        f"- **Inference Latency:** `{lat['single_flow_median_ms']:.2f} ms` single-flow median | `{lat['ms_per_1000_flows']:.2f} ms` per 1,000 flows\n",
        "| Operating Point | MSE Threshold | Precision | Recall | F1 | Op. Benign FPR |",
        "|---|---:|---:|---:|---:|---:|",
        f"| **Calibrated (`{report['calibration']['selection_strategy']}`)** | `{t_chosen['threshold']:.5f}` | "
        f"{t_chosen['precision']:.4f} | {t_chosen['recall']:.4f} | **{t_chosen['f1']:.4f}** | **{t_chosen['operational_fpr']*100:.2f}%** |",
        f"| Unsupervised Benign Val p95 Baseline | `{t_p95['threshold']:.5f}` | "
        f"{t_p95['precision']:.4f} | {t_p95['recall']:.4f} | {t_p95['f1']:.4f} | {t_p95['operational_fpr']*100:.2f}% |\n",
        "## Per-Class Flagging Rate at Calibrated Threshold (Test Set)\n",
        "| Category | Support | Flagged as Anomalous | Flag Rate (FPR for Benign / Recall for Attacks) | Median Anomaly Score |",
        "|---|---:|---:|---:|---:|",
    ]
    for cls_name, stats in report["test_metrics"]["per_class_detection"].items():
        lines.append(
            f"| `{cls_name}` | {stats['support']:,} | {stats['flagged_count']:,} | "
            f"{stats['flag_rate']*100:.2f}% | {stats['median_anomaly_score']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_autoencoder_for_dataset(dataset: str) -> dict[str, Any]:
    """Train, calibrate, evaluate, and save a tabular Keras Autoencoder for one dataset."""
    cfg = load_training_config()
    seed = int(cfg["random_seed"])
    ae_cfg = cfg["autoencoder"]
    lat_cfg = cfg["latency_benchmark"]

    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)

    proc_dir = settings.resolve_path(settings.processed_dir) / dataset
    prep_path = settings.resolve_path(settings.artifacts_dir) / "preprocessors" / f"{dataset}_prep.joblib"
    model_dir = settings.resolve_path(settings.artifacts_dir) / "models" / dataset
    eval_dir = settings.resolve_path(settings.reports_dir) / "evaluation"
    model_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=== Phase 3 Autoencoder Training: %s ===", dataset.upper())
    bundle = joblib.load(prep_path)

    # 1. Load Benign-only training split
    train_df = pd.read_parquet(proc_dir / "train.parquet")
    benign_train_df = train_df.loc[train_df["y_binary"] == 0]
    total_benign_train = len(benign_train_df)
    max_samples = int(ae_cfg["max_benign_train_samples"][dataset])

    if total_benign_train > max_samples:
        idx = rng.choice(total_benign_train, size=max_samples, replace=False)
        benign_train_df = benign_train_df.iloc[idx]
        logger.info(
            "Subsampled %d / %d Benign training rows (seed=%d) for CPU-tractable Keras training.",
            max_samples, total_benign_train, seed,
        )

    X_train_benign = transform_features(benign_train_df, bundle, mode="ae")
    del train_df, benign_train_df
    gc.collect()

    # 2. Load validation split (Benign subset for early stopping; full val for threshold calibration)
    val_df = pd.read_parquet(proc_dir / "val.parquet")
    X_val = transform_features(val_df, bundle, mode="ae")
    y_val_bin = val_df["y_binary"].to_numpy(dtype=np.int32)
    X_val_benign = X_val[y_val_bin == 0]
    del val_df
    gc.collect()

    input_dim = int(X_train_benign.shape[1])
    model = build_tabular_autoencoder(
        input_dim=input_dim,
        hidden_dims=[int(u) for u in ae_cfg["hidden_dims"]],
        latent_dim=int(ae_cfg["latent_dim"]),
        dropout=float(ae_cfg["dropout"]),
        learning_rate=float(ae_cfg["learning_rate"]),
        name=f"{dataset}_autoencoder",
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(ae_cfg["early_stopping_patience"]),
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=0,
        ),
    ]

    logger.info("Training %s Autoencoder (input_dim=%d, train_benign=%d)...", dataset, input_dim, len(X_train_benign))
    t0 = time.perf_counter()
    history = model.fit(
        X_train_benign,
        X_train_benign,
        validation_data=(X_val_benign, X_val_benign),
        epochs=int(ae_cfg["epochs"]),
        batch_size=int(ae_cfg["batch_size"]),
        shuffle=True,
        callbacks=callbacks,
        verbose=2,
    )
    train_sec = round(time.perf_counter() - t0, 2)
    epochs_run = len(history.history["loss"])
    best_val_loss = round(float(min(history.history["val_loss"])), 6)

    del X_train_benign, X_val_benign
    gc.collect()

    # 3. Calibrate threshold strictly on validation split
    val_mse = compute_reconstruction_mse(model, X_val)
    calibration = calibrate_threshold_on_validation(
        val_mse, y_val_bin, max_fpr=float(ae_cfg["max_fpr_for_threshold"])
    )
    chosen_tau = float(calibration["chosen_threshold"])
    p95_tau = float(calibration["benign_val_mse_stats"]["p95"])
    logger.info(
        "[%s] Calibrated MSE threshold=%.6f (val F1=%.4f, val FPR=%.2f%%)",
        dataset,
        chosen_tau,
        calibration["validation_metrics_at_chosen_threshold"]["val_f1"],
        calibration["validation_metrics_at_chosen_threshold"]["val_fpr"] * 100,
    )
    del X_val, val_mse
    gc.collect()

    # 4. Evaluate on untouched held-out test split
    test_df = pd.read_parquet(proc_dir / "test.parquet")
    X_test = transform_features(test_df, bundle, mode="ae")
    y_test_bin = test_df["y_binary"].to_numpy(dtype=np.int32)
    attack_cats = test_df["attack_cat"].astype(str).to_numpy()

    test_mse = compute_reconstruction_mse(model, X_test)
    test_scores = normalize_anomaly_scores(test_mse, chosen_tau)

    roc_auc = round(float(roc_auc_score(y_test_bin, test_scores)), 5)
    pr_auc = round(float(average_precision_score(y_test_bin, test_scores)), 5)
    at_chosen = _evaluate_at_threshold(y_test_bin, test_mse, chosen_tau)
    at_p95 = _evaluate_at_threshold(y_test_bin, test_mse, p95_tau)

    per_class_det: dict[str, Any] = {}
    benign_name = bundle["id_to_attack_cat"]["0"]
    ordered_classes = [benign_name] + sorted(c for c in np.unique(attack_cats).tolist() if c != benign_name)
    for cls_name in ordered_classes:
        mask = attack_cats == cls_name
        flagged = int(np.sum(test_mse[mask] >= chosen_tau))
        sup = int(np.sum(mask))
        per_class_det[cls_name] = {
            "support": sup,
            "flagged_count": flagged,
            "flag_rate": round(flagged / sup, 4) if sup > 0 else 0.0,
            "median_anomaly_score": round(float(np.median(test_scores[mask])), 4),
        }

    latency = _benchmark_ae_latency(
        model, X_test, single_runs=lat_cfg["single_flow_runs"], batch_size=lat_cfg["batch_size"]
    )

    # 5. Save native Keras artifact + lightweight threshold metadata JSON
    keras_path = model_dir / "autoencoder.keras"
    model.save(keras_path)
    artifact_mb = round(keras_path.stat().st_size / (1024 * 1024), 3)

    meta_path = model_dir / "autoencoder_meta.json"
    meta_payload = {
        "dataset": dataset,
        "artifact_path": str(keras_path.relative_to(settings.project_root)),
        "preprocessor_path": str(prep_path.relative_to(settings.project_root)),
        "input_dim": input_dim,
        "threshold_mse": chosen_tau,
        "benign_val_p95_mse": p95_tau,
        "score_formula": "mse / (mse + threshold_mse)",
        "test_roc_auc": roc_auc,
        "test_pr_auc": pr_auc,
        "test_f1_at_threshold": at_chosen["f1"],
        "test_fpr_at_threshold": at_chosen["operational_fpr"],
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    report: dict[str, Any] = {
        "dataset": dataset,
        "random_seed": seed,
        "input_dim": input_dim,
        "architecture": {
            "hidden_dims": ae_cfg["hidden_dims"],
            "latent_dim": ae_cfg["latent_dim"],
            "dropout": ae_cfg["dropout"],
            "total_params": int(model.count_params()),
        },
        "training": {
            "benign_train_rows_total": total_benign_train,
            "benign_train_rows_used": min(total_benign_train, max_samples),
            "epochs_run": epochs_run,
            "best_val_benign_mse": best_val_loss,
            "train_seconds": train_sec,
        },
        "calibration": calibration,
        "test_metrics": {
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "at_chosen_threshold": at_chosen,
            "at_benign_p95_baseline": at_p95,
            "per_class_detection": per_class_det,
        },
        "latency": latency,
        "artifact_path": str(keras_path.relative_to(settings.project_root)),
        "artifact_size_mb": artifact_mb,
    }

    md_text = _render_markdown(report)
    json_path = eval_dir / f"{dataset}_autoencoder_report.json"
    md_path = eval_dir / f"{dataset}_autoencoder_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")

    logger.info("Saved %s Autoencoder report to %s and %s", dataset, json_path, md_path)
    print("\n" + md_text)
    del X_test, test_df, model
    tf.keras.backend.clear_session()
    gc.collect()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Keras tabular Autoencoder.")
    parser.add_argument(
        "--dataset",
        choices=("unsw_nb15", "cicids2017", "all"),
        default="unsw_nb15",
        help="Dataset to train Autoencoder on.",
    )
    args = parser.parse_args()
    targets = ["unsw_nb15", "cicids2017"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        run_autoencoder_for_dataset(ds)


if __name__ == "__main__":
    main()