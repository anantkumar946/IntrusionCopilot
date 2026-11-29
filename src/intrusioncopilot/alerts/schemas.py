"""Pydantic schemas for ML security alerts and agentic triage persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_alert_id() -> str:
    """Generate a compact, unique alert identifier."""
    return f"ALT-{uuid4().hex[:12].upper()}"


class NetworkContext(BaseModel):
    """Network flow metadata available for contextual alert analysis."""

    src_ip: str | None = Field(default=None, description="Optional source IP when provided by upstream sensor.")
    dst_ip: str | None = Field(default=None, description="Optional destination IP when provided by upstream sensor.")
    source_port: int | None = Field(default=None, ge=0, le=65535)
    destination_port: int | None = Field(default=None, ge=0, le=65535)
    proto: str | None = Field(default=None, description="Transport/network protocol (e.g., tcp, udp).")
    service: str | None = Field(default=None, description="Application service (e.g., http, dns, unknown).")
    state: str | None = Field(default=None, description="Connection state (e.g., FIN, INT, CON).")
    flow_duration: float | None = Field(default=None)
    total_bytes: float | None = Field(default=None)
    total_packets: float | None = Field(default=None)
    extra: dict[str, Any] = Field(default_factory=dict)


class ModelMetadata(BaseModel):
    """Metadata describing the ML/DL models that produced the alert."""

    dataset_source: Literal["unsw_nb15", "cicids2017"]
    supervised_model: str
    binary_model: str | None = None
    autoencoder_used: bool = False
    anomaly_threshold_mse: float | None = None
    inference_latency_ms: float | None = Field(default=None, ge=0.0)


class SecurityAlert(BaseModel):
    """Schema-validated security alert emitted by the ML detection layer."""

    alert_id: str = Field(default_factory=new_alert_id)
    timestamp: datetime = Field(default_factory=utc_now)
    dataset_source: Literal["unsw_nb15", "cicids2017"]
    predicted_label: Literal["Benign", "Malicious"]
    attack_category: str = Field(min_length=1)
    confidence_score: float = Field(ge=0.0, le=1.0)
    binary_malicious_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    top_class_probabilities: dict[str, float] = Field(default_factory=dict)
    anomaly_score: float | None = Field(default=None, ge=0.0, le=1.0)
    reconstruction_mse: float | None = Field(default=None, ge=0.0)
    is_anomalous: bool | None = None
    network_context: NetworkContext = Field(default_factory=NetworkContext)
    model_metadata: ModelMetadata
    top_features: dict[str, float | str | None] = Field(default_factory=dict)


class TriageSummary(BaseModel):
    """Structured output persisted after Phase 5 LangGraph four-agent triage."""

    severity: Literal["Low", "Medium", "High", "Critical"]
    priority_score: int = Field(ge=1, le=100)
    severity_justification: str
    context_summary: str
    related_alert_ids: list[str] = Field(default_factory=list)
    incident_summary: str
    threat_explanation: str
    investigation_steps: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    human_supervision_notice: str = Field(
        default="Advisory only: human SOC analyst review and authorization are required before any response action."
    )
    agent_latencies_ms: dict[str, float] = Field(default_factory=dict)
    total_triage_latency_ms: float = Field(ge=0.0)
    llm_provider: str
    llm_model: str
    triaged_at: datetime = Field(default_factory=utc_now)


class StoredAlertRecord(BaseModel):
    """Combined alert and optional triage assessment retrieved from SQLite."""

    alert: SecurityAlert
    triage: TriageSummary | None = None