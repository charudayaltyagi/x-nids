"""FastAPI service for explainable network intrusion predictions."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.explain import predict_with_explanation
from src.live_monitor import LiveFlowMonitor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALERTS_DB_PATH = PROJECT_ROOT / "alerts.db"

app = FastAPI(title="Explainable Network Intrusion Detection System")
monitor: LiveFlowMonitor


class PredictionRequest(BaseModel):
    """Request body containing numeric flow features and a confidence threshold."""

    features: dict[str, float]
    threshold: float = Field(default=0.75, ge=0.0, le=1.0)


class MonitorStartRequest(BaseModel):
    """Request body selecting a local network interface for packet capture."""

    interface: str = Field(min_length=1)


def log_alert(result: dict[str, Any], database_path: Path = ALERTS_DB_PATH) -> None:
    """Persist non-benign and review-required predictions to SQLite."""
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                explanation_json TEXT NOT NULL
            )
            """
        )
        import json

        connection.execute(
            """
            INSERT INTO alerts (created_at, prediction, confidence, explanation_json)
            VALUES (?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                result["prediction"],
                result["confidence"],
                json.dumps(result["top_features"]),
            ),
        )


def _log_monitor_alert(event: dict[str, Any]) -> None:
    """Persist only non-benign or review-required monitor events."""
    if event["needs_review"] or event["prediction"].casefold() not in {"benign", "normal"}:
        log_alert(event)


monitor = LiveFlowMonitor(on_result=_log_monitor_alert)
app.router.on_shutdown.append(monitor.stop)


@app.get("/")
def dashboard() -> FileResponse:
    """Serve the local live-monitor dashboard."""
    return FileResponse(Path(__file__).with_name("dashboard.html"))


@app.get("/monitor/interfaces")
def monitor_interfaces() -> list[dict[str, str]]:
    """Return network adapters available to Scapy/Npcap."""
    return monitor.list_interfaces()


@app.post("/monitor/start")
def start_monitor(request: MonitorStartRequest) -> dict[str, Any]:
    """Start opt-in packet-header monitoring on one selected adapter."""
    try:
        return monitor.start(request.interface)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.post("/monitor/stop")
def stop_monitor() -> dict[str, Any]:
    """Stop packet capture and discard flows that have not completed."""
    return monitor.stop()


@app.get("/monitor/status")
def monitor_status() -> dict[str, Any]:
    """Return current live capture status and processing counts."""
    return monitor.status()


@app.get("/monitor/events")
def monitor_events(limit: int = Query(default=100, ge=1, le=200)) -> list[dict[str, Any]]:
    """Return recent classified flows for the local dashboard."""
    return monitor.recent_events()[:limit]


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    """Return a prediction and explanation for a network flow."""
    result = predict_with_explanation(request.features, threshold=request.threshold)
    if result["needs_review"] or result["prediction"].casefold() not in {"benign", "normal"}:
        log_alert(result)
    return result
