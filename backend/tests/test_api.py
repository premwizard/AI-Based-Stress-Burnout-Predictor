"""Integration tests for FastAPI REST endpoints and WebSocket telemetry stream."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import AppSettings


def test_api_session_calibration_label_and_ml_train_flow(tmp_path: Path) -> None:
    cfg = AppSettings(data_dir=tmp_path)
    app = create_app(custom_settings=cfg)

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # Start session without OS hooks so tests run cleanly in any environment
        start_resp = client.post(
            "/api/collector/start",
            json={
                "user_id": "tester",
                "task_type": "calibration_stress",
                "enable_audio": False,
                "attach_os_hooks": False,
            },
        )
        assert start_resp.status_code == 200
        session_id = start_resp.json()["session"]["session_id"]

        time.sleep(0.05)
        now = time.time()
        # Inject browser calibration events inside the active session window
        batch_resp = client.post(
            "/api/calibration/events",
            json={
                "keystrokes": [
                    {"timestamp": now - 0.04, "category": "ALPHA", "dwell_ms": 80.0},
                    {"timestamp": now - 0.03, "category": "BACKSPACE", "dwell_ms": 95.0},
                    {"timestamp": now - 0.02, "category": "BACKSPACE", "dwell_ms": 90.0},
                    {"timestamp": now - 0.01, "category": "ALPHA", "dwell_ms": 75.0},
                ],
                "mouse_moves": [
                    {"timestamp": now - 0.04 + i * 0.0015, "x": 100.0 + i * 8.0, "y": 200.0 + (i % 2) * 15.0}
                    for i in range(25)
                ],
                "mouse_clicks": [
                    {"timestamp": now - 0.03, "x": 300.0, "y": 300.0, "button": "left", "pressed": True},
                    {"timestamp": now - 0.02, "x": 302.0, "y": 301.0, "button": "left", "pressed": True},
                    {"timestamp": now - 0.01, "x": 299.0, "y": 303.0, "button": "left", "pressed": True},
                ],
            },
        )
        assert batch_resp.status_code == 200
        assert batch_resp.json()["ingested"] >= 30

        # Submit self-report label (flushes window + saves label)
        label_resp = client.post(
            "/api/labels",
            json={
                "session_id": session_id,
                "user_id": "tester",
                "task_type": "calibration_stress",
                "stress_level": 72.0,
                "burnout_risk": 40.0,
                "mental_fatigue": 58.0,
                "productivity_score": 61.0,
                "notes": "Calibration run",
            },
        )
        assert label_resp.status_code == 200

        # Stop session
        stop_resp = client.post("/api/collector/stop")
        assert stop_resp.status_code == 200
        assert stop_resp.json()["session"]["is_active"] is False

        # Export dataset -> 1 window
        export_resp = client.post("/api/ml/export")
        assert export_resp.status_code == 200
        assert export_resp.json()["rows_exported"] >= 1

        # Training without bootstrap when < 12 rows returns 400
        fail_train = client.post("/api/ml/train", json={"bootstrap_if_empty": False})
        assert fail_train.status_code == 400

        # Training with explicit demo bootstrap succeeds and loads live predictor
        train_resp = client.post("/api/ml/train", json={"bootstrap_if_empty": True})
        assert train_resp.status_code == 200
        assert train_resp.json()["ml_status"]["model_loaded"] is True

        # Recent windows endpoint now includes live ML predictions
        recent_resp = client.get(f"/api/windows/recent?session_id={session_id}")
        assert recent_resp.status_code == 200
        items = recent_resp.json()["items"]
        assert len(items) >= 1
        assert items[0]["prediction"] is not None
        assert 0.0 <= items[0]["prediction"]["stress_level"] <= 100.0


def test_websocket_initial_state(tmp_path: Path) -> None:
    cfg = AppSettings(data_dir=tmp_path)
    app = create_app(custom_settings=cfg)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "initial_state"
            assert "status" in msg
