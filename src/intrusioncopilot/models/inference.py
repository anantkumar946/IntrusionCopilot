"""Unified ML inference wrapper (XGBoost/RF supervised + Keras Autoencoder) for IntrusionCopilot."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from intrusioncopilot.config import settings
from intrusioncopilot.data.preprocess_cicids import add_cicids_engineered_features
from intrusioncopilot.data.preprocess_unsw import add_unsw_engineered_features
from intrusioncopilot.models.metrics import transform_features
from intrusioncopilot.utils.logging import get_logger

logger = get_logger(__name__)

DatasetName = Literal["unsw_nb15", "cicids2017"]


@dataclass
class DetectionResult:
    """Raw structured output emitted by the ML detection layer before alert formatting."""

    dataset_source: DatasetName
    predicted_label: Literal["Benign", "Malicious"]
    attack_category: str
    confidence_score: float
    binary_malicious_probability: float
    top_class_probabilities: dict[str, float]
    anomaly_score: float | None
    reconstruction_mse: float | None
    anomaly_threshold_mse: float | None
    is_anomalous: bool | None
    network_context: dict[str, Any]
    top_features: dict[str, float | str | None]
    model_metadata: dict[str, Any]


def _load_supervised_model(artifact_path: Path) -> Any:
    """Load a persisted supervised classifier (.ubj for XGBoost, .joblib for Random Forest)."""
    if artifact_path.suffix == ".ubj":
        clf = xgb.XGBClassifier(device="cpu")
        clf.load_model(artifact_path)
        return clf
    return joblib.load(artifact_path)


def _extract_network_context(dataset: DatasetName, row: pd.Series) -> dict[str, Any]:
    """Extract human-readable network telemetry from a flow row for alert context."""
    ctx: dict[str, Any] = {}
    if dataset == "unsw_nb15":
        ctx["proto"] = str(row.get("proto", "unknown"))
        ctx["service"] = str(row.get("service", "unknown"))
        ctx["state"] = str(row.get("state", "unknown"))
        if pd.notna(row.get("dur")):
            ctx["flow_duration"] = round(float(row["dur"]), 6)
        if pd.notna(row.get("total_bytes")):
            ctx["total_bytes"] = float(row["total_bytes"])
        if pd.notna(row.get("total_pkts")):
            ctx["total_packets"] = float(row["total_pkts"])
        ctx["extra"] = {
            k: round(float(row[k]), 4)
            for k in ("sbytes", "dbytes", "spkts", "dpkts", "rate", "sttl", "dttl")
            if k in row and pd.notna(row[k])
        }
    else:
        dport = row.get("Destination Port")
        if pd.notna(dport):
            ctx["destination_port"] = int(round(float(dport)))
        if pd.notna(row.get("Flow Duration")):
            ctx["flow_duration"] = round(float(row["Flow Duration"]), 2)
        if pd.notna(row.get("total_packets")):
            ctx["total_packets"] = float(row["total_packets"])
        fwd_b = row.get("Total Length of Fwd Packets", 0.0)
        bwd_b = row.get("Total Length of Bwd Packets", 0.0)
        if pd.notna(fwd_b) and pd.notna(bwd_b):
            ctx["total_bytes"] = float(fwd_b) + float(bwd_b)
        ctx["extra"] = {
            k: round(float(row[k]), 4)
            for k in (
                "Flow Bytes/s",
                "Flow Packets/s",
                "Total Fwd Packets",
                "Total Backward Packets",
                "SYN Flag Count",
                "ACK Flag Count",
                "Init_Win_bytes_forward",
            )
            if k in row and pd.notna(row[k])
        }
    return ctx


class IntrusionDetector:
    """Loads saved preprocessors, supervised classifiers, and Autoencoder for unified inference."""

    def __init__(
        self,
        dataset: DatasetName,
        model_choice: Literal["xgb", "rf", "selected"] = "xgb",
        use_autoencoder: bool = True,
    ) -> None:
        self.dataset: DatasetName = dataset
        self.model_choice = model_choice
        self.use_autoencoder = use_autoencoder

        prep_path = settings.resolve_path(settings.artifacts_dir) / "preprocessors" / f"{dataset}_prep.joblib"
        model_dir = settings.resolve_path(settings.artifacts_dir) / "models" / dataset
        manifest_path = model_dir / "manifest.json"

        if not prep_path.exists():
            raise FileNotFoundError(f"Missing preprocessor bundle: {prep_path}")
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing model manifest: {manifest_path}")

        self.bundle: dict[str, Any] = joblib.load(prep_path)
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.id_to_attack_cat: dict[int, str] = {
            int(k): str(v) for k, v in self.bundle["id_to_attack_cat"].items()
        }
        self.benign_name: str = self.id_to_attack_cat[0]
        self.feature_columns: list[str] = list(self.bundle["feature_columns"])
        self.raw_feature_columns: list[str] = list(self.bundle["raw_feature_columns"])
        self.categorical_columns: list[str] = list(self.bundle.get("categorical_columns", []))

        # Resolve supervised model paths
        mc_choice = (
            self.manifest["models"]["multiclass"]["selected_model"]
            if model_choice == "selected"
            else model_choice
        )
        bin_choice = (
            self.manifest["models"]["binary"]["selected_model"]
            if model_choice == "selected"
            else model_choice
        )
        mc_rel = self.manifest["models"]["multiclass"][f"{mc_choice}_artifact"]
        bin_rel = self.manifest["models"]["binary"][f"{bin_choice}_artifact"]

        self.mc_model_name = f"{mc_choice}_multiclass"
        self.bin_model_name = f"{bin_choice}_binary"
        self.mc_model = _load_supervised_model(settings.resolve_path(Path(mc_rel)))
        self.bin_model = _load_supervised_model(settings.resolve_path(Path(bin_rel)))

        # Precompute top-10 global feature names by importance for alert snapshots
        importances = getattr(self.mc_model, "feature_importances_", None)
        tree_names = list(self.bundle["tree_feature_names"])
        if importances is not None and len(importances) == len(tree_names):
            top_idx = np.argsort(importances)[::-1][:10]
            self.top_feature_names: list[str] = [tree_names[int(i)] for i in top_idx]
        else:
            self.top_feature_names = self.feature_columns[:10]

        # Optionally load Autoencoder
        self.ae_model: Any | None = None
        self.ae_threshold_mse: float | None = None
        if use_autoencoder:
            ae_keras_path = model_dir / "autoencoder.keras"
            ae_meta_path = model_dir / "autoencoder_meta.json"
            if ae_keras_path.exists() and ae_meta_path.exists():
                import tensorflow as tf

                self.ae_model = tf.keras.models.load_model(ae_keras_path)
                ae_meta = json.loads(ae_meta_path.read_text(encoding="utf-8"))
                self.ae_threshold_mse = float(ae_meta["threshold_mse"])
                logger.info(
                    "Loaded %s detector (mc=%s, bin=%s, ae_threshold=%.6f)",
                    dataset, self.mc_model_name, self.bin_model_name, self.ae_threshold_mse,
                )
            else:
                logger.warning("Autoencoder artifacts not found in %s; running supervised-only.", model_dir)
                self.use_autoencoder = False

    def _prepare_dataframe(self, flows: list[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
        """Align raw or pre-engineered flow inputs to the exact feature schema."""
        df = flows.copy() if isinstance(flows, pd.DataFrame) else pd.DataFrame(flows)

        # Ensure all raw feature columns exist
        for col in self.raw_feature_columns:
            if col not in df.columns:
                df[col] = "unknown" if col in self.categorical_columns else np.nan

        # Normalize categorical strings if present
        for col in self.categorical_columns:
            val = df[col].astype(str).str.strip()
            if col == "proto":
                val = val.str.lower()
            elif col == "service":
                val = val.str.lower().replace({"-": "unknown", "": "unknown", "nan": "unknown"})
            df[col] = val

        # Ensure numeric raw columns are numeric floats (coercing invalid strings/infs to NaN)
        cat_set = set(self.categorical_columns)
        for col in self.raw_feature_columns:
            if col not in cat_set:
                df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

        # Compute engineered features if any are missing
        missing_eng = [c for c in self.bundle["engineered_columns"] if c not in df.columns]
        if missing_eng:
            if self.dataset == "unsw_nb15":
                df = add_unsw_engineered_features(df)
            else:
                df = add_cicids_engineered_features(df)

        return df[self.feature_columns].reset_index(drop=True)

    def predict_batch(self, flows: list[dict[str, Any]] | pd.DataFrame) -> list[DetectionResult]:
        """Run unified supervised + Autoencoder inference on one or more network flows."""
        t0 = time.perf_counter()
        df = self._prepare_dataframe(flows)
        X_tree = transform_features(df, self.bundle, mode="tree")

        mc_proba = self.mc_model.predict_proba(X_tree)
        mc_preds = np.argmax(mc_proba, axis=1)
        bin_proba = self.bin_model.predict_proba(X_tree)[:, 1]

        ae_mse: np.ndarray | None = None
        ae_scores: np.ndarray | None = None
        if self.ae_model is not None and self.ae_threshold_mse is not None:
            X_ae = transform_features(df, self.bundle, mode="ae")
            recon = self.ae_model(X_ae, training=False).numpy()
            ae_mse = np.mean(np.square(X_ae - recon), axis=1, dtype=np.float32)
            tau = max(self.ae_threshold_mse, 1e-12)
            ae_scores = (np.maximum(ae_mse, 0.0) / (np.maximum(ae_mse, 0.0) + tau)).astype(np.float32)

        total_ms = (time.perf_counter() - t0) * 1000.0
        per_flow_ms = round(total_ms / max(len(df), 1), 3)

        results: list[DetectionResult] = []
        for idx in range(len(df)):
            row = df.iloc[idx]
            pred_id = int(mc_preds[idx])
            probs = mc_proba[idx]
            attack_cat = self.id_to_attack_cat[pred_id]
            pred_label: Literal["Benign", "Malicious"] = "Benign" if pred_id == 0 else "Malicious"
            confidence = round(float(probs[pred_id]), 5)
            bin_prob = round(float(bin_proba[idx]), 5)

            top3_idx = np.argsort(probs)[::-1][:3]
            top3_probs = {self.id_to_attack_cat[int(i)]: round(float(probs[int(i)]), 4) for i in top3_idx}

            mse_val = round(float(ae_mse[idx]), 6) if ae_mse is not None else None
            score_val = round(float(ae_scores[idx]), 5) if ae_scores is not None else None
            is_anom = (
                bool(mse_val >= self.ae_threshold_mse)
                if (mse_val is not None and self.ae_threshold_mse is not None)
                else None
            )

            top_feats: dict[str, float | str | None] = {}
            for fname in self.top_feature_names:
                val = row.get(fname)
                if pd.isna(val):
                    top_feats[fname] = None
                elif isinstance(val, (int, float, np.integer, np.floating)):
                    top_feats[fname] = round(float(val), 4)
                else:
                    top_feats[fname] = str(val)

            results.append(
                DetectionResult(
                    dataset_source=self.dataset,
                    predicted_label=pred_label,
                    attack_category=attack_cat,
                    confidence_score=confidence,
                    binary_malicious_probability=bin_prob,
                    top_class_probabilities=top3_probs,
                    anomaly_score=score_val,
                    reconstruction_mse=mse_val,
                    anomaly_threshold_mse=round(self.ae_threshold_mse, 6) if self.ae_threshold_mse is not None else None,
                    is_anomalous=is_anom,
                    network_context=_extract_network_context(self.dataset, row),
                    top_features=top_feats,
                    model_metadata={
                        "dataset_source": self.dataset,
                        "supervised_model": self.mc_model_name,
                        "binary_model": self.bin_model_name,
                        "autoencoder_used": self.ae_model is not None,
                        "anomaly_threshold_mse": (
                            round(self.ae_threshold_mse, 6) if self.ae_threshold_mse is not None else None
                        ),
                        "inference_latency_ms": per_flow_ms,
                    },
                )
            )
        return results

    def predict_single(self, flow: dict[str, Any]) -> DetectionResult:
        """Run unified inference on a single network flow dictionary."""
        return self.predict_batch([flow])[0]


def load_sample_flows(
    dataset: DatasetName,
    n: int = 10,
    malicious_ratio: float = 0.7,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sample real held-out test flows (features + ground-truth labels) for demos and replay."""
    proc_path = settings.resolve_path(settings.processed_dir) / dataset / "test.parquet"
    if not proc_path.exists():
        raise FileNotFoundError(f"Missing processed test split: {proc_path}")

    df = pd.read_parquet(proc_path)
    n_mal = min(int(round(n * malicious_ratio)), int((df["y_binary"] == 1).sum()))
    n_ben = min(n - n_mal, int((df["y_binary"] == 0).sum()))

    mal_df = df.loc[df["y_binary"] == 1]
    ben_df = df.loc[df["y_binary"] == 0]

    # Sample diverse attack categories where possible
    sampled_parts: list[pd.DataFrame] = []
    if n_mal > 0:
        sampled_parts.append(mal_df.sample(n=n_mal, random_state=seed))
    if n_ben > 0:
        sampled_parts.append(ben_df.sample(n=n_ben, random_state=seed))

    sample_df = pd.concat(sampled_parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    target_cols = {"y_binary", "y_multiclass", "attack_cat"}
    feature_cols = [c for c in sample_df.columns if c not in target_cols]

    features_list = sample_df[feature_cols].to_dict(orient="records")
    truth_list = sample_df[["y_binary", "attack_cat"]].to_dict(orient="records")
    return features_list, truth_list