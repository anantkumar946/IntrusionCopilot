"""Decoupled alert generation layer converting ML DetectionResults into Pydantic SecurityAlerts.

Quick smoke demo:
    uv run python -m intrusioncopilot.alerts.generator
"""

from __future__ import annotations

import json
from typing import Any

from intrusioncopilot.alerts.schemas import ModelMetadata, NetworkContext, SecurityAlert
from intrusioncopilot.models.inference import DetectionResult, IntrusionDetector, load_sample_flows
from intrusioncopilot.utils.logging import get_logger

logger = get_logger(__name__)


def generate_security_alert(
    detection: DetectionResult,
    extra_context: dict[str, Any] | None = None,
) -> SecurityAlert:
    """Convert an ML DetectionResult into a strictly schema-validated SecurityAlert."""
    ctx_data = dict(detection.network_context)
    if extra_context:
        for key in ("src_ip", "dst_ip", "source_port", "destination_port", "proto", "service", "state"):
            if key in extra_context and extra_context[key] is not None:
                ctx_data[key] = extra_context[key]
        extra_dict = dict(ctx_data.get("extra", {}))
        for key, val in extra_context.items():
            if key not in {"src_ip", "dst_ip", "source_port", "destination_port", "proto", "service", "state"}:
                extra_dict[key] = val
        ctx_data["extra"] = extra_dict

    return SecurityAlert(
        dataset_source=detection.dataset_source,
        predicted_label=detection.predicted_label,
        attack_category=detection.attack_category,
        confidence_score=detection.confidence_score,
        binary_malicious_probability=detection.binary_malicious_probability,
        top_class_probabilities=detection.top_class_probabilities,
        anomaly_score=detection.anomaly_score,
        reconstruction_mse=detection.reconstruction_mse,
        is_anomalous=detection.is_anomalous,
        network_context=NetworkContext(**ctx_data),
        model_metadata=ModelMetadata(**detection.model_metadata),
        top_features=detection.top_features,
    )


def _run_smoke_demo() -> None:
    """Replay 3 real held-out test flows per dataset through inference -> alert generation."""
    for ds in ("unsw_nb15", "cicids2017"):
        detector = IntrusionDetector(dataset=ds, model_choice="xgb", use_autoencoder=True)
        flows, truths = load_sample_flows(dataset=ds, n=3, malicious_ratio=0.7, seed=42)
        detections = detector.predict_batch(flows)
        alerts = [generate_security_alert(det) for det in detections]
        logger.info("Generated %d validated SecurityAlerts for %s", len(alerts), ds)
        print(f"\n=== Sample Alert ({ds}) | Ground Truth: {truths[0]['attack_cat']} ===")
        print(json.dumps(alerts[0].model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    _run_smoke_demo()