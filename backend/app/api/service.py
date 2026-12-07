"""Orchestration service connecting collectors, feature extraction, storage, and Pure ML."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from fastapi import WebSocket

from app.collector.input_hooks import DesktopTelemetryCollector
from app.config import AppSettings, settings as default_settings
from app.features.extractor import FeatureExtractor
from app.ml.dataset import generate_demo_training_dataframe, load_training_dataframe
from app.ml.predictor import PredictionResult, StressBurnoutPredictor
from app.ml.trainer import ModelTrainingReport, StressBurnoutTrainer
from app.schemas import (
    BehavioralFeatureWindow,
    CollectorStatus,
    KeyCategory,
    SessionLabel,
    SessionRecord,
)
from app.storage.database import TelemetryStorage

logger = logging.getLogger(__name__)


class TelemetryService:
    """Coordinates live telemetry collection, windowing, ML inference, and WS broadcast."""

    def __init__(self, settings: AppSettings = default_settings) -> None:
        self.settings = settings
        self.settings.ensure_directories()

        self.storage = TelemetryStorage(settings.sqlite_path)
        self.extractor = FeatureExtractor(settings=settings)
        self.collector = DesktopTelemetryCollector(settings=settings, enable_audio=True)
        self.trainer = StressBurnoutTrainer(model_dir=settings.model_dir)
        self.predictor = StressBurnoutPredictor(model_dir=settings.model_dir)

        self._active_session: SessionRecord | None = None
        self._last_prediction: PredictionResult | None = None
        self._last_window: BehavioralFeatureWindow | None = None
        self._ws_clients: set[WebSocket] = set()
        self._loop_task: asyncio.Task[None] | None = None
        self._os_hooks_attached: bool = False
        self._tick_seconds: float = min(5.0, settings.window_step_seconds)

    @property
    def active_session(self) -> SessionRecord | None:
        return self._active_session

    def get_status(self) -> dict[str, Any]:
        col_status: CollectorStatus = self.collector.status()
        return {
            "collector": col_status.model_dump(),
            "os_hooks_attached": self._os_hooks_attached,
            "active_session": self._active_session.model_dump() if self._active_session else None,
            "model_loaded": self.predictor.is_loaded,
            "model_version": self.predictor.model_version,
        }

    async def start_session(
        self,
        user_id: str = "default",
        task_type: str = "other",
        enable_audio: bool = True,
        attach_os_hooks: bool = True,
    ) -> SessionRecord:
        if self._active_session is not None:
            await self.stop_session()

        session = self.storage.create_session(user_id=user_id, task_type=task_type)
        self._active_session = session
        self._last_prediction = None
        self._last_window = None
        self.collector._enable_audio = enable_audio

        if attach_os_hooks:
            try:
                self.collector.start(session.session_id)
                self._os_hooks_attached = True
            except Exception as exc:
                logger.warning("OS hooks failed to attach (%s); browser-event mode remains active.", exc)
                self._os_hooks_attached = False
        else:
            self._os_hooks_attached = False

        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._telemetry_loop())

        await self._broadcast({"type": "session_started", "session": session.model_dump()})
        return session

    async def stop_session(self) -> SessionRecord | None:
        if self._active_session is None:
            return None

        if self._loop_task is not None and not self._loop_task.done():
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
        self._loop_task = None

        self.flush_latest_window(force=True)
        self.collector.stop()
        self._os_hooks_attached = False

        ended_session = self._active_session
        self.storage.end_session(ended_session.session_id)
        updated = self.storage.get_session(ended_session.session_id)
        self._active_session = None

        await self._broadcast(
            {"type": "session_stopped", "session": updated.model_dump() if updated else None}
        )
        return updated

    def pause(self) -> CollectorStatus:
        self.collector.pause()
        return self.collector.status()

    def resume(self) -> CollectorStatus:
        self.collector.resume()
        return self.collector.status()

    def ingest_browser_events(
        self,
        keystrokes: list[dict[str, Any]],
        mouse_moves: list[dict[str, Any]],
        mouse_clicks: list[dict[str, Any]],
    ) -> int:
        """Accept privacy-safe anonymized events from the Calibration Lab UI."""
        if self._active_session is None:
            return 0
        count = 0
        for k in keystrokes:
            cat = KeyCategory(k["category"])
            ts = float(k["timestamp"])
            dwell_ms = k.get("dwell_ms")
            self.collector.record_key_press(
                cat,
                f"web:{ts}",
                timestamp=ts - (dwell_ms if dwell_ms is not None else 60.0) / 1000.0,
            )
            ev = self.collector.record_key_release(cat, f"web:{ts}", timestamp=ts)
            if ev is not None:
                count += 1
        for m in mouse_moves:
            self.collector.record_mouse_move(float(m["x"]), float(m["y"]), timestamp=float(m["timestamp"]))
            count += 1
        for c in mouse_clicks:
            self.collector.record_mouse_click(
                float(c["x"]),
                float(c["y"]),
                button=str(c.get("button", "left")),
                pressed=bool(c.get("pressed", True)),
                timestamp=float(c["timestamp"]),
            )
            count += 1
        return count

    def flush_latest_window(
        self, force: bool = False
    ) -> tuple[BehavioralFeatureWindow | None, PredictionResult | None]:
        """Extract features over the latest sliding window, persist, and run ML prediction."""
        if self._active_session is None:
            return None, None

        now = time.time()
        window_start = max(self._active_session.started_at, now - self.settings.window_seconds)
        min_span = 0.01 if force else 1.0
        if now - window_start < min_span:
            return None, None

        keys, moves, clicks, audio = self.collector.snapshot_window(window_start, now)
        window = self.extractor.extract_window(
            session_id=self._active_session.session_id,
            user_id=self._active_session.user_id,
            window_start=window_start,
            window_end=now,
            keystrokes=keys,
            mouse_moves=moves,
            mouse_clicks=clicks,
            audio_frames=audio,
        )
        self.storage.insert_feature_window(window)
        self._last_window = window

        prediction = self.predictor.predict(window) if self.predictor.is_loaded else None
        self._last_prediction = prediction
        return window, prediction

    def submit_label(self, label: SessionLabel) -> int:
        """Persist a labeled ground-truth check-in and flush the latest window first."""
        if self._active_session and self._active_session.session_id == label.session_id:
            self.flush_latest_window(force=True)
        return self.storage.insert_label(label)

    def train_models(
        self,
        use_optuna: bool = False,
        n_trials: int = 12,
        bootstrap_if_empty: bool = False,
    ) -> ModelTrainingReport:
        """Export labeled SQLite data to Parquet and train Pure ML LightGBM models."""
        df = self.storage.export_labeled_dataset(self.settings.dataset_path)
        is_demo = False
        if len(df) < 12:
            if bootstrap_if_empty:
                df = generate_demo_training_dataframe()
                df.to_parquet(self.settings.dataset_path, index=False)
                is_demo = True
            else:
                raise ValueError(
                    f"Only {len(df)} labeled windows found; collect at least 12 labeled windows "
                    "in the Calibration Lab (or enable Demo Bootstrap) before training."
                )

        report = self.trainer.train(
            df=df,
            use_optuna=use_optuna,
            n_trials=n_trials,
            is_demo_bootstrap=is_demo,
        )
        self.predictor.reload()
        return report

    def get_ml_status(self) -> dict[str, Any]:
        stats = self.storage.get_dataset_stats()
        parquet_rows = 0
        if self.settings.dataset_path.exists():
            try:
                parquet_df = load_training_dataframe(self.settings.dataset_path)
                parquet_rows = len(parquet_df)
            except Exception:
                parquet_rows = 0

        return {
            "model_loaded": self.predictor.is_loaded,
            "model_version": self.predictor.model_version,
            "report": self.predictor.get_report(),
            "dataset_stats": stats,
            "parquet_rows": parquet_rows,
            "dataset_path": str(self.settings.dataset_path),
        }

    async def register_ws(self, ws: WebSocket) -> None:
        await ws.accept()
        self._ws_clients.add(ws)
        await ws.send_json(
            {
                "type": "initial_state",
                "status": self.get_status(),
                "window": self._last_window.model_dump() if self._last_window else None,
                "prediction": self._last_prediction.model_dump() if self._last_prediction else None,
            }
        )

    def unregister_ws(self, ws: WebSocket) -> None:
        self._ws_clients.discard(ws)

    async def _broadcast(self, payload: dict[str, Any]) -> None:
        if not self._ws_clients:
            return
        stale: list[WebSocket] = []
        for client in list(self._ws_clients):
            try:
                await client.send_json(payload)
            except Exception:
                stale.append(client)
        for client in stale:
            self._ws_clients.discard(client)

    async def _telemetry_loop(self) -> None:
        while self._active_session is not None:
            await asyncio.sleep(self._tick_seconds)
            if self._active_session is None:
                break
            window, prediction = self.flush_latest_window()
            await self._broadcast(
                {
                    "type": "telemetry_update",
                    "status": self.get_status(),
                    "window": window.model_dump() if window else None,
                    "prediction": prediction.model_dump() if prediction else None,
                }
            )

    async def shutdown(self) -> None:
        await self.stop_session()
