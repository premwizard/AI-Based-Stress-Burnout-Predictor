"""OS-wide keyboard and mouse collector with privacy-first anonymization."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Callable

from app.collector.audio_pressure import AudioPressureMonitor
from app.collector.privacy import (
    classify_pynput_key,
    get_active_window_title,
    is_sensitive_window,
)
from app.config import AppSettings, settings as default_settings
from app.schemas import (
    AudioEnvelopeFrame,
    CollectorStatus,
    KeyCategory,
    KeystrokeEvent,
    MouseClickEvent,
    MouseMoveEvent,
)

logger = logging.getLogger(__name__)


class DesktopTelemetryCollector:
    """
    Collects privacy-safe behavioral telemetry across the desktop.
    Never logs raw characters, typed strings, or raw audio waveforms.
    """

    def __init__(
        self,
        settings: AppSettings = default_settings,
        window_title_provider: Callable[[], str] = get_active_window_title,
        enable_audio: bool = True,
    ) -> None:
        self.settings = settings
        self._window_title_provider = window_title_provider
        self._enable_audio = enable_audio

        self._lock = threading.Lock()
        self._keystrokes: deque[KeystrokeEvent] = deque(maxlen=settings.max_buffer_events)
        self._mouse_moves: deque[MouseMoveEvent] = deque(maxlen=settings.max_buffer_events)
        self._mouse_clicks: deque[MouseClickEvent] = deque(maxlen=settings.max_buffer_events)
        self._pressed_keys: dict[str, tuple[float, KeyCategory]] = {}
        self._last_key_release_ts: float | None = None

        self._running = False
        self._manual_paused = False
        self._auto_paused_reason: str | None = None
        self._last_window_check_ts = 0.0
        self._session_id: str | None = None

        self._kb_listener: object | None = None
        self._mouse_listener: object | None = None
        self.audio_monitor = AudioPressureMonitor(
            sample_rate=settings.audio_sample_rate,
            block_size=settings.audio_block_size,
            retention_seconds=settings.audio_retention_seconds,
        )

    def _is_collection_blocked(self, now: float) -> bool:
        if self._manual_paused:
            return True
        if now - self._last_window_check_ts >= 0.5:
            self._last_window_check_ts = now
            title = self._window_title_provider()
            if is_sensitive_window(title, self.settings.sensitive_window_keywords):
                self._auto_paused_reason = "sensitive_window_detected"
            else:
                self._auto_paused_reason = None
        return self._auto_paused_reason is not None

    def record_key_press(
        self,
        category: KeyCategory,
        token_id: str,
        timestamp: float | None = None,
    ) -> None:
        """Record an anonymized key-down timestamp in RAM."""
        ts = timestamp if timestamp is not None else time.time()
        with self._lock:
            if self._is_collection_blocked(ts):
                return
            if token_id not in self._pressed_keys:
                self._pressed_keys[token_id] = (ts, category)

    def record_key_release(
        self,
        category: KeyCategory,
        token_id: str,
        timestamp: float | None = None,
    ) -> KeystrokeEvent | None:
        """Record an anonymized keystroke event with computed dwell and flight times."""
        ts = timestamp if timestamp is not None else time.time()
        with self._lock:
            if self._is_collection_blocked(ts):
                self._pressed_keys.pop(token_id, None)
                return None

            press_info = self._pressed_keys.pop(token_id, None)
            dwell_ms: float | None = None
            flight_ms: float | None = None

            if press_info is not None:
                press_ts, press_cat = press_info
                category = press_cat
                dwell_ms = max(0.0, min((ts - press_ts) * 1000.0, 30000.0))
                if self._last_key_release_ts is not None:
                    flight_ms = max(0.0, min((press_ts - self._last_key_release_ts) * 1000.0, 300000.0))

            self._last_key_release_ts = ts
            event = KeystrokeEvent(
                timestamp=ts,
                category=category,
                dwell_ms=dwell_ms,
                flight_ms=flight_ms,
            )
            self._keystrokes.append(event)
            return event

    def record_mouse_move(self, x: float, y: float, timestamp: float | None = None) -> None:
        ts = timestamp if timestamp is not None else time.time()
        with self._lock:
            if self._is_collection_blocked(ts):
                return
            self._mouse_moves.append(MouseMoveEvent(timestamp=ts, x=float(x), y=float(y)))

    def record_mouse_click(
        self,
        x: float,
        y: float,
        button: str = "left",
        pressed: bool = True,
        timestamp: float | None = None,
    ) -> None:
        ts = timestamp if timestamp is not None else time.time()
        normalized_btn = button if button in {"left", "right", "middle"} else "other"
        with self._lock:
            if self._is_collection_blocked(ts):
                return
            self._mouse_clicks.append(
                MouseClickEvent(
                    timestamp=ts,
                    x=float(x),
                    y=float(y),
                    button=normalized_btn,  # type: ignore[arg-type]
                    pressed=pressed,
                )
            )

    def start(self, session_id: str) -> None:
        """Start OS-wide keyboard/mouse listeners and optional audio pressure monitor."""
        if self._running:
            return
        self._session_id = session_id
        self._running = True

        if self._enable_audio:
            self.audio_monitor.start()

        try:
            from pynput import keyboard, mouse

            def _on_press(key: object) -> None:
                cat, token = classify_pynput_key(key)
                self.record_key_press(cat, token)

            def _on_release(key: object) -> None:
                cat, token = classify_pynput_key(key)
                self.record_key_release(cat, token)

            def _on_move(x: float, y: float) -> None:
                self.record_mouse_move(x, y)

            def _on_click(x: float, y: float, button: object, pressed: bool) -> None:
                btn_name = getattr(button, "name", "other")
                self.record_mouse_click(x, y, button=btn_name, pressed=pressed)

            self._kb_listener = keyboard.Listener(on_press=_on_press, on_release=_on_release)
            self._mouse_listener = mouse.Listener(on_move=_on_move, on_click=_on_click)
            self._kb_listener.start()  # type: ignore[attr-defined]
            self._mouse_listener.start()  # type: ignore[attr-defined]
        except Exception as exc:
            logger.error("Failed to start pynput listeners: %s", exc)
            self.stop()
            raise

    def stop(self) -> None:
        """Stop all input and audio listeners."""
        self._running = False
        for listener in (self._kb_listener, self._mouse_listener):
            if listener is not None:
                try:
                    listener.stop()  # type: ignore[attr-defined]
                except Exception as exc:
                    logger.debug("Error stopping input listener: %s", exc)
        self._kb_listener = None
        self._mouse_listener = None
        self.audio_monitor.stop()
        with self._lock:
            self._pressed_keys.clear()

    def pause(self) -> None:
        with self._lock:
            self._manual_paused = True
            self._pressed_keys.clear()

    def resume(self) -> None:
        with self._lock:
            self._manual_paused = False

    def snapshot_window(
        self,
        window_start: float,
        window_end: float,
    ) -> tuple[
        list[KeystrokeEvent],
        list[MouseMoveEvent],
        list[MouseClickEvent],
        list[AudioEnvelopeFrame],
    ]:
        """Return immutable lists of telemetry events within [window_start, window_end]."""
        with self._lock:
            keys = [e for e in self._keystrokes if window_start <= e.timestamp <= window_end]
            moves = [e for e in self._mouse_moves if window_start <= e.timestamp <= window_end]
            clicks = [e for e in self._mouse_clicks if window_start <= e.timestamp <= window_end]
        audio = self.audio_monitor.get_frames(start_ts=window_start - 0.1, end_ts=window_end + 0.1)
        return keys, moves, clicks, audio

    def status(self) -> CollectorStatus:
        with self._lock:
            return CollectorStatus(
                running=self._running,
                paused=self._manual_paused or (self._auto_paused_reason is not None),
                auto_paused_reason=self._auto_paused_reason,
                audio_enabled=self.audio_monitor.enabled,
                session_id=self._session_id,
                buffered_keystrokes=len(self._keystrokes),
                buffered_mouse_moves=len(self._mouse_moves),
                buffered_clicks=len(self._mouse_clicks),
                buffered_audio_frames=len(self.audio_monitor.get_frames()),
            )
