"""FastAPI backend service and real-time WebSocket telemetry hub."""

from app.api.main import app, create_app

__all__ = ["app", "create_app"]
