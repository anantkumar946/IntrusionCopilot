"""Lightweight SQLite persistence layer for SecurityAlerts and LangGraph triage history."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from intrusioncopilot.alerts.schemas import SecurityAlert, StoredAlertRecord, TriageSummary
from intrusioncopilot.config import settings
from intrusioncopilot.utils.logging import get_logger

logger = get_logger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    dataset_source TEXT NOT NULL,
    predicted_label TEXT NOT NULL,
    attack_category TEXT NOT NULL,
    confidence_score REAL NOT NULL,
    anomaly_score REAL,
    proto TEXT,
    service TEXT,
    destination_port INTEGER,
    alert_json TEXT NOT NULL,
    severity TEXT,
    priority_score INTEGER,
    triage_json TEXT,
    triaged_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON alerts(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_dataset_cat ON alerts(dataset_source, attack_category);
CREATE INDEX IF NOT EXISTS idx_alerts_context ON alerts(dataset_source, destination_port, service, proto);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);
"""


class AlertStore:
    """SQLite repository storing alerts and triage outputs for Context Agent & dashboard queries."""

    def __init__(self, db_path: Path | None = None) -> None:
        resolved = settings.resolve_path(db_path or settings.alert_db_path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = resolved
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def _row_to_record(self, row: sqlite3.Row) -> StoredAlertRecord:
        alert = SecurityAlert.model_validate_json(row["alert_json"])
        triage = TriageSummary.model_validate_json(row["triage_json"]) if row["triage_json"] else None
        return StoredAlertRecord(alert=alert, triage=triage)

    def save_alert(self, alert: SecurityAlert) -> str:
        """Insert or update a schema-validated SecurityAlert."""
        ctx = alert.network_context
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO alerts (
                    alert_id, timestamp, dataset_source, predicted_label, attack_category,
                    confidence_score, anomaly_score, proto, service, destination_port, alert_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(alert_id) DO UPDATE SET
                    alert_json = excluded.alert_json,
                    confidence_score = excluded.confidence_score,
                    anomaly_score = excluded.anomaly_score
                """,
                (
                    alert.alert_id,
                    alert.timestamp.isoformat(),
                    alert.dataset_source,
                    alert.predicted_label,
                    alert.attack_category,
                    alert.confidence_score,
                    alert.anomaly_score,
                    ctx.proto,
                    ctx.service,
                    ctx.destination_port,
                    alert.model_dump_json(),
                ),
            )
        return alert.alert_id

    def save_triage(self, alert_id: str, triage: TriageSummary) -> bool:
        """Attach a LangGraph TriageSummary to an existing alert record."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE alerts
                SET severity = ?, priority_score = ?, triage_json = ?, triaged_at = ?
                WHERE alert_id = ?
                """,
                (
                    triage.severity,
                    triage.priority_score,
                    triage.model_dump_json(),
                    triage.triaged_at.isoformat(),
                    alert_id,
                ),
            )
            return cur.rowcount > 0

    def get_alert(self, alert_id: str) -> StoredAlertRecord | None:
        """Fetch a single alert and its triage result by alert_id."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def list_alerts(
        self,
        limit: int = 50,
        offset: int = 0,
        dataset_source: str | None = None,
        predicted_label: str | None = None,
        attack_category: str | None = None,
        severity: str | None = None,
    ) -> list[StoredAlertRecord]:
        """List recent alerts with optional filtering for the API and Streamlit dashboard."""
        clauses: list[str] = []
        params: list[Any] = []
        if dataset_source:
            clauses.append("dataset_source = ?")
            params.append(dataset_source)
        if predicted_label:
            clauses.append("predicted_label = ?")
            params.append(predicted_label)
        if attack_category:
            clauses.append("attack_category = ?")
            params.append(attack_category)
        if severity:
            clauses.append("severity = ?")
            params.append(severity)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM alerts {where} ORDER BY timestamp DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def find_similar_alerts(self, alert: SecurityAlert, limit: int = 5) -> list[StoredAlertRecord]:
        """Query historical alerts matching dataset + attack category or shared network context.

        Always excludes the current alert_id and returns an empty list when no matches exist.
        """
        ctx = alert.network_context
        match_conditions = ["attack_category = ?"]
        params: list[Any] = [alert.dataset_source, alert.alert_id, alert.attack_category]

        if ctx.destination_port is not None:
            match_conditions.append("destination_port = ?")
            params.append(ctx.destination_port)
        if ctx.service and ctx.service != "unknown":
            match_conditions.append("service = ?")
            params.append(ctx.service)

        or_clause = " OR ".join(match_conditions)
        sql = f"""
            SELECT * FROM alerts
            WHERE dataset_source = ?
              AND alert_id != ?
              AND predicted_label = 'Malicious'
              AND ({or_clause})
            ORDER BY
                CASE WHEN attack_category = ? THEN 0 ELSE 1 END,
                timestamp DESC
            LIMIT ?
        """
        params.extend([alert.attack_category, limit])

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_stats(self) -> dict[str, Any]:
        """Compute aggregate alert statistics for FastAPI and Streamlit KPI cards."""
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0])
            triaged = int(conn.execute("SELECT COUNT(*) FROM alerts WHERE triage_json IS NOT NULL").fetchone()[0])

            label_rows = conn.execute(
                "SELECT predicted_label, COUNT(*) AS cnt FROM alerts GROUP BY predicted_label"
            ).fetchall()
            cat_rows = conn.execute(
                "SELECT attack_category, COUNT(*) AS cnt FROM alerts GROUP BY attack_category ORDER BY cnt DESC"
            ).fetchall()
            sev_rows = conn.execute(
                "SELECT severity, COUNT(*) AS cnt FROM alerts WHERE severity IS NOT NULL GROUP BY severity"
            ).fetchall()
            ds_rows = conn.execute(
                "SELECT dataset_source, COUNT(*) AS cnt FROM alerts GROUP BY dataset_source"
            ).fetchall()

        return {
            "total_alerts": total,
            "triaged_alerts": triaged,
            "by_predicted_label": {r["predicted_label"]: int(r["cnt"]) for r in label_rows},
            "by_attack_category": {r["attack_category"]: int(r["cnt"]) for r in cat_rows},
            "by_severity": {r["severity"]: int(r["cnt"]) for r in sev_rows},
            "by_dataset": {r["dataset_source"]: int(r["cnt"]) for r in ds_rows},
        }                       