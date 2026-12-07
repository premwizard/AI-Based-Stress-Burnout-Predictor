"""FastAPI application factory, REST endpoints, and WebSocket telemetry stream."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from app.api.service import TelemetryService
from app.config import AppSettings, settings as default_settings
from app.schemas import KeyCategory, SessionLabel


class StartSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(default="default", min_length=1, max_length=64)
    task_type: Literal[
        "baseline",
        "coding",
        "writing",
        "gaming",
        "calibration_relaxed",
        "calibration_stress",
        "other",
    ] = "other"
    enable_audio: bool = True
    attach_os_hooks: bool = True


class SubmitLabelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str | None = Field(default=None, min_length=1)
    user_id: str = Field(default="default", min_length=1, max_length=64)
    task_type: Literal[
        "baseline",
        "coding",
        "writing",
        "gaming",
        "calibration_relaxed",
        "calibration_stress",
        "other",
    ] = "other"
    stress_level: float = Field(..., ge=0.0, le=100.0)
    burnout_risk: float = Field(..., ge=0.0, le=100.0)
    mental_fatigue: float = Field(..., ge=0.0, le=100.0)
    productivity_score: float = Field(..., ge=0.0, le=100.0)
    notes: str = Field(default="", max_length=500)


class BrowserKeyEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: float = Field(..., ge=0.0)
    category: KeyCategory
    dwell_ms: float | None = Field(default=None, ge=0.0, le=30000.0)
    flight_ms: float | None = Field(default=None, ge=0.0, le=300000.0)


class BrowserMouseMove(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: float = Field(..., ge=0.0)
    x: float
    y: float


class BrowserMouseClick(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: float = Field(..., ge=0.0)
    x: float
    y: float
    button: Literal["left", "right", "middle", "other"] = "left"
    pressed: bool = True


class BrowserCalibrationBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    keystrokes: list[BrowserKeyEvent] = Field(default_factory=list, max_length=2000)
    mouse_moves: list[BrowserMouseMove] = Field(default_factory=list, max_length=5000)
    mouse_clicks: list[BrowserMouseClick] = Field(default_factory=list, max_length=1000)


class TrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    use_optuna: bool = False
    n_trials: int = Field(default=10, ge=2, le=50)
    bootstrap_if_empty: bool = False


def create_app(custom_settings: AppSettings | None = None) -> FastAPI:
    """Create a configured FastAPI application instance."""
    cfg = custom_settings or default_settings
    service = TelemetryService(settings=cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await service.shutdown()

    application = FastAPI(
        title="AI-Based Stress & Burnout Predictor",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.telemetry_service = service

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "timestamp": time.time()}

    @application.get("/api/collector/status")
    async def collector_status() -> dict[str, Any]:
        return service.get_status()

    @application.post("/api/collector/start")
    async def start_collector(payload: StartSessionRequest) -> dict[str, Any]:
        session = await service.start_session(
            user_id=payload.user_id,
            task_type=payload.task_type,
            enable_audio=payload.enable_audio,
            attach_os_hooks=payload.attach_os_hooks,
        )
        return {"session": session.model_dump(), "status": service.get_status()}

    @application.post("/api/collector/stop")
    async def stop_collector() -> dict[str, Any]:
        session = await service.stop_session()
        return {"session": session.model_dump() if session else None, "status": service.get_status()}

    @application.post("/api/collector/pause")
    async def pause_collector() -> dict[str, Any]:
        status = service.pause()
        return {"collector": status.model_dump()}

    @application.post("/api/collector/resume")
    async def resume_collector() -> dict[str, Any]:
        status = service.resume()
        return {"collector": status.model_dump()}

    @application.post("/api/calibration/events")
    async def ingest_calibration_events(batch: BrowserCalibrationBatch) -> dict[str, Any]:
        if service.active_session is None:
            raise HTTPException(status_code=400, detail="No active telemetry session.")
        ingested = service.ingest_browser_events(
            keystrokes=[k.model_dump() for k in batch.keystrokes],
            mouse_moves=[m.model_dump() for m in batch.mouse_moves],
            mouse_clicks=[c.model_dump() for c in batch.mouse_clicks],
        )
        return {"ingested": ingested, "session_id": service.active_session.session_id}

    @application.post("/api/collector/flush")
    async def flush_window() -> dict[str, Any]:
        if service.active_session is None:
            raise HTTPException(status_code=400, detail="No active telemetry session.")
        window, prediction = service.flush_latest_window()
        return {
            "window": window.model_dump() if window else None,
            "prediction": prediction.model_dump() if prediction else None,
        }

    @application.get("/api/windows/recent")
    async def recent_windows(
        limit: int = Query(default=40, ge=1, le=500),
        session_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        windows = service.storage.get_feature_windows(session_id=session_id, limit=limit)
        items = []
        for w in reversed(windows):
            pred = service.predictor.predict(w) if service.predictor.is_loaded else None
            items.append(
                {
                    "window": w.model_dump(),
                    "prediction": pred.model_dump() if pred else None,
                }
            )
        return {"items": items, "count": len(items)}

    @application.post("/api/labels")
    async def submit_label(payload: SubmitLabelRequest) -> dict[str, Any]:
        sid = payload.session_id or (
            service.active_session.session_id if service.active_session else None
        )
        if sid is None:
            raise HTTPException(status_code=400, detail="Provide session_id or start an active session.")
        if service.storage.get_session(sid) is None:
            raise HTTPException(status_code=404, detail=f"Session '{sid}' not found.")

        label = SessionLabel(
            session_id=sid,
            user_id=payload.user_id,
            timestamp=time.time(),
            task_type=payload.task_type,
            stress_level=payload.stress_level,
            burnout_risk=payload.burnout_risk,
            mental_fatigue=payload.mental_fatigue,
            productivity_score=payload.productivity_score,
            notes=payload.notes,
        )
        label_id = service.submit_label(label)
        return {"label_id": label_id, "label": label.model_dump()}

    @application.get("/api/ml/status")
    async def ml_status() -> dict[str, Any]:
        return service.get_ml_status()

    @application.post("/api/ml/export")
    async def ml_export() -> dict[str, Any]:
        df = service.storage.export_labeled_dataset(cfg.dataset_path)
        return {
            "rows_exported": int(len(df)),
            "dataset_path": str(cfg.dataset_path),
        }

    @application.post("/api/ml/train")
    async def ml_train(payload: TrainRequest) -> dict[str, Any]:
        try:
            report = await asyncio.to_thread(
                service.train_models,
                payload.use_optuna,
                payload.n_trials,
                payload.bootstrap_if_empty,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "report": report.model_dump(),
            "ml_status": service.get_ml_status(),
        }

    @application.websocket("/ws/telemetry")
    async def telemetry_ws(websocket: WebSocket) -> None:
        await service.register_ws(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            service.unregister_ws(websocket)
        except Exception:
            service.unregister_ws(websocket)

    return application


app = create_app()
