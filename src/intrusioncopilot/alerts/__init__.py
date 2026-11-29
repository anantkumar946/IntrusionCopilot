"""Structured security alert schemas, generation, and local SQLite persistence."""

from intrusioncopilot.alerts.generator import generate_security_alert
from intrusioncopilot.alerts.schemas import (
    ModelMetadata,
    NetworkContext,
    SecurityAlert,
    StoredAlertRecord,
    TriageSummary,
)
from intrusioncopilot.alerts.store import AlertStore

__all__ = [
    "AlertStore",
    "ModelMetadata",
    "NetworkContext",
    "SecurityAlert",
    "StoredAlertRecord",
    "TriageSummary",
    "generate_security_alert",
]