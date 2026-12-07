"""Privacy-safe OS telemetry collectors (keyboard timing, mouse kinematics, audio pressure)."""

from app.collector.audio_pressure import AudioPressureMonitor
from app.collector.input_hooks import DesktopTelemetryCollector
from app.collector.privacy import classify_key_name, is_sensitive_window

__all__ = [
    "AudioPressureMonitor",
    "DesktopTelemetryCollector",
    "classify_key_name",
    "is_sensitive_window",
]
