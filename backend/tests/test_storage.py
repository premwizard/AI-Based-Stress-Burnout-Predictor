"""Tests for SQLite telemetry persistence and Parquet ML dataset export."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.features.extractor import FeatureExtractor
from app.schemas import KeyCategory, KeystrokeEvent, SessionLabel
from app.storage.database import TelemetryStorage


def test_sqlite_session_windows_and_parquet_export(tmp_path: Path) -> None:
    db_path = tmp_path / "telemetry.db"
    parquet_path = tmp_path / "dataset.parquet"
    storage = TelemetryStorage(db_path)

    session = storage.create_session(user_id="student_1", task_type="calibration_stress", started_at=1000.0)
    fetched = storage.get_session(session.session_id)
    assert fetched is not None
    assert fetched.is_active is True

    extractor = FeatureExtractor()
    w1 = extractor.extract_window(
        session_id=session.session_id,
        user_id="student_1",
        window_start=1000.0,
        window_end=1030.0,
        keystrokes=[
            KeystrokeEvent(timestamp=1005.0, category=KeyCategory.ALPHA, dwell_ms=80.0, flight_ms=120.0),
            KeystrokeEvent(timestamp=1005.2, category=KeyCategory.BACKSPACE, dwell_ms=90.0, flight_ms=110.0),
        ],
        mouse_moves=[],
        mouse_clicks=[],
        audio_frames=[],
    )
    w2 = extractor.extract_window(
        session_id=session.session_id,
        user_id="student_1",
        window_start=1015.0,
        window_end=1045.0,
        keystrokes=[],
        mouse_moves=[],
        mouse_clicks=[],
        audio_frames=[],
    )

    inserted = storage.insert_feature_windows_batch([w1, w2])
    assert inserted == 2

    windows = storage.get_feature_windows(session_id=session.session_id)
    assert len(windows) == 2

    storage.insert_label(
        SessionLabel(
            session_id=session.session_id,
            user_id="student_1",
            timestamp=1040.0,
            task_type="calibration_stress",
            stress_level=78.0,
            burnout_risk=45.0,
            mental_fatigue=62.0,
            productivity_score=55.0,
            notes="Timed test",
        )
    )
    storage.end_session(session.session_id, ended_at=1050.0)
    ended = storage.get_session(session.session_id)
    assert ended is not None and ended.is_active is False

    df = storage.export_labeled_dataset(parquet_path, label_horizon_seconds=120.0)
    assert len(df) == 2
    assert parquet_path.exists()
    loaded = pd.read_parquet(parquet_path)
    assert list(loaded["stress_level"]) == [78.0, 78.0]
