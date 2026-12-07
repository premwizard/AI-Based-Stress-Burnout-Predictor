"""Tests for privacy guarantees: key anonymization, sensitive window blocking, and RAM-only audio."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from app.collector.audio_pressure import AudioPressureMonitor
from app.collector.input_hooks import DesktopTelemetryCollector
from app.collector.privacy import classify_key_name, is_sensitive_window
from app.config import AppSettings
from app.schemas import KeyCategory, KeystrokeEvent


def test_key_classification_never_retains_characters() -> None:
    assert classify_key_name("a") == KeyCategory.ALPHA
    assert classify_key_name("Z") == KeyCategory.ALPHA
    assert classify_key_name("7") == KeyCategory.DIGIT
    assert classify_key_name(" ") == KeyCategory.SPACE
    assert classify_key_name("Key.backspace") == KeyCategory.BACKSPACE
    assert classify_key_name("Key.delete") == KeyCategory.DELETE
    assert classify_key_name("Key.shift_l") == KeyCategory.MODIFIER
    assert classify_key_name("Key.f5") == KeyCategory.FUNCTION
    assert classify_key_name("@") == KeyCategory.PUNCTUATION

    # KeystrokeEvent strictly forbids extra fields like raw char/text
    with pytest.raises(ValidationError):
        KeystrokeEvent(timestamp=100.0, category=KeyCategory.ALPHA, char="secret")  # type: ignore[call-arg]


def test_sensitive_window_auto_pauses_collector() -> None:
    current_title = "VS Code - main.py"
    collector = DesktopTelemetryCollector(
        settings=AppSettings(),
        window_title_provider=lambda: current_title,
        enable_audio=False,
    )

    collector.record_key_press(KeyCategory.ALPHA, "tok1", timestamp=10.0)
    ev1 = collector.record_key_release(KeyCategory.ALPHA, "tok1", timestamp=10.1)
    assert ev1 is not None
    assert collector.status().paused is False

    # Switch to a password manager -> auto-paused after window check interval
    current_title = "Bitwarden - Vault"
    collector.record_key_press(KeyCategory.ALPHA, "tok2", timestamp=11.0)
    ev2 = collector.record_key_release(KeyCategory.ALPHA, "tok2", timestamp=11.1)
    assert ev2 is None
    status = collector.status()
    assert status.paused is True
    assert status.auto_paused_reason == "sensitive_window_detected"
    assert status.buffered_keystrokes == 1

    # Manual pause/resume also blocks events cleanly
    current_title = "Notes.txt"
    collector.pause()
    collector.record_mouse_move(100.0, 200.0, timestamp=12.0)
    assert collector.status().buffered_mouse_moves == 0
    collector.resume()
    collector.record_mouse_move(105.0, 205.0, timestamp=12.6)
    assert collector.status().buffered_mouse_moves == 1


def test_is_sensitive_window_helper() -> None:
    keywords = ("password", "incognito", "1password")
    assert is_sensitive_window("Google Chrome - Incognito", keywords) is True
    assert is_sensitive_window("1Password Lock", keywords) is True
    assert is_sensitive_window("PyCharm Project", keywords) is False
    assert is_sensitive_window("", keywords) is False


def test_audio_pressure_monitor_discards_raw_samples() -> None:
    monitor = AudioPressureMonitor(sample_rate=16000, block_size=320)
    quiet = np.full(320, 0.001, dtype=np.float32)
    loud = np.full(320, 0.5, dtype=np.float32)

    f1 = monitor.process_audio_frame(quiet, timestamp=100.0)
    f2 = monitor.process_audio_frame(loud, timestamp=100.02)

    assert f2.rms_db > f1.rms_db
    assert f2.peak_db > f1.peak_db
    frames = monitor.get_frames()
    assert len(frames) == 2
    # Ensure only envelope metadata is stored
    assert not hasattr(frames[0], "pcm_samples")
    assert not hasattr(frames[0], "raw_audio")
