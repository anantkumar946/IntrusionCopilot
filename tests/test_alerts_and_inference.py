"""Unit & integration tests for unified ML inference, Pydantic alerts, and SQLite AlertStore."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from intrusioncopilot.alerts.generator import generate_security_alert
from intrusioncopilot.alerts.schemas import ModelMetadata, NetworkContext, SecurityAlert, TriageSummary
from intrusioncopilot.alerts.store import AlertStore
from intrusioncopilot.models.inference import IntrusionDetector, load_sample_flows


def test_security_alert_schema_validation() -> None:
    valid = SecurityAlert(
        dataset_source="unsw_nb15",
        predicted_label="Malicious",
        attack_category="Exploits",
        confidence_score=0.92,
        anomaly_score=0.74,
        network_context=NetworkContext(proto="tcp", service="http", state="FIN"),
        model_metadata=ModelMetadata(
            dataset_source="unsw_nb15",
            supervised_model="xgb_multiclass",
            autoencoder_used=True,
        ),
        top_features={"sttl": 254.0, "sbytes": 1240.0},
    )
    assert valid.alert_id.startswith("ALT-")

    # Reject out-of-range confidence
    with pytest.raises(ValidationError):
        SecurityAlert(
            dataset_source="unsw_nb15",
            predicted_label="Malicious",
            attack_category="Exploits",
            confidence_score=1.45,
            model_metadata=ModelMetadata(dataset_source="unsw_nb15", supervised_model="xgb_multiclass"),
        )


def test_sqlite_alert_store_crud_and_similarity(tmp_path: Path) -> None:
    store = AlertStore(db_path=tmp_path / "test_alerts.db")

    alert_1 = SecurityAlert(
        dataset_source="cicids2017",
        predicted_label="Malicious",
        attack_category="DDoS",
        confidence_score=0.99,
        anomaly_score=0.81,
        network_context=NetworkContext(destination_port=80, total_packets=120.0),
        model_metadata=ModelMetadata(dataset_source="cicids2017", supervised_model="xgb_multiclass"),
    )
    alert_2 = SecurityAlert(
        dataset_source="cicids2017",
        predicted_label="Malicious",
        attack_category="DDoS",
        confidence_score=0.97,
        anomaly_score=0.78,
        network_context=NetworkContext(destination_port=80, total_packets=95.0),
        model_metadata=ModelMetadata(dataset_source="cicids2017", supervised_model="xgb_multiclass"),
    )
    alert_benign = SecurityAlert(
        dataset_source="cicids2017",
        predicted_label="Benign",
        attack_category="BENIGN",
        confidence_score=0.99,
        anomaly_score=0.12,
        network_context=NetworkContext(destination_port=443),
        model_metadata=ModelMetadata(dataset_source="cicids2017", supervised_model="xgb_multiclass"),
    )

    store.save_alert(alert_1)
    assert store.find_similar_alerts(alert_1) == []  # Never matches itself

    store.save_alert(alert_2)
    store.save_alert(alert_benign)

    similar = store.find_similar_alerts(alert_2, limit=5)
    assert len(similar) == 1
    assert similar[0].alert.alert_id == alert_1.alert_id

    triage = TriageSummary(
        severity="High",
        priority_score=85,
        severity_justification="High-confidence DDoS on port 80 with elevated anomaly score.",
        context_summary="1 prior DDoS alert observed on destination port 80.",
        related_alert_ids=[alert_1.alert_id],
        incident_summary="Potential volumetric DDoS targeting HTTP port 80.",
        threat_explanation="Sustained high-rate packet bursts toward port 80 consistent with DDoS.",
        investigation_steps=["Check web server SYN backlog and rate limits."],
        recommended_actions=["Review upstream rate-limiting policies with network team."],
        total_triage_latency_ms=420.5,
        llm_provider="groq",
        llm_model="llama-3.3-70b-versatile",
    )
    assert store.save_triage(alert_2.alert_id, triage) is True

    fetched = store.get_alert(alert_2.alert_id)
    assert fetched is not None
    assert fetched.triage is not None
    assert fetched.triage.severity == "High"

    stats = store.get_stats()
    assert stats["total_alerts"] == 3
    assert stats["triaged_alerts"] == 1
    assert stats["by_predicted_label"]["Malicious"] == 2
    assert stats["by_severity"]["High"] == 1


@pytest.mark.parametrize("dataset", ["unsw_nb15", "cicids2017"])
def test_live_detector_and_alert_generation(dataset: str, tmp_path: Path) -> None:
    detector = IntrusionDetector(dataset=dataset, model_choice="xgb", use_autoencoder=True)
    flows, _ = load_sample_flows(dataset=dataset, n=4, malicious_ratio=0.75, seed=42)
    detections = detector.predict_batch(flows)
    assert len(detections) == 4

    store = AlertStore(db_path=tmp_path / f"{dataset}_live.db")
    for det in detections:
        alert = generate_security_alert(det)
        assert 0.0 <= alert.confidence_score <= 1.0
        assert alert.anomaly_score is not None
        assert 0.0 <= alert.anomaly_score < 1.0
        assert len(alert.top_features) > 0
        store.save_alert(alert)

    assert store.get_stats()["total_alerts"] == 4