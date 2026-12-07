"""Unit tests for sliding-window behavioral feature extraction."""

from __future__ import annotations

import math

from app.features.extractor import FeatureExtractor
from app.schemas import (
    AudioEnvelopeFrame,
    KeyCategory,
    KeystrokeEvent,
    MouseClickEvent,
    MouseMoveEvent,
)


def test_empty_window_returns_safe_defaults() -> None:
    extractor = FeatureExtractor()
    feat = extractor.extract_window(
        session_id="s1",
        window_start=100.0,
        window_end=130.0,
        keystrokes=[],
        mouse_moves=[],
        mouse_clicks=[],
        audio_frames=[],
    )
    assert feat.keystroke_count == 0
    assert feat.estimated_wpm == 0.0
    assert feat.mouse_jerk_mean == 0.0
    assert feat.rage_click_events == 0
    assert feat.idle_seconds == 30.0
    assert feat.active_ratio == 0.0


def test_typing_speed_variation_and_error_bursts() -> None:
    extractor = FeatureExtractor()
    keys: list[KeystrokeEvent] = []
    # Bucket 0 (0-5s): slow typing (5 chars)
    for i in range(5):
        keys.append(KeystrokeEvent(timestamp=100.5 + i * 0.8, category=KeyCategory.ALPHA, dwell_ms=80.0, flight_ms=720.0))
    # Bucket 1 (5-10s): fast burst (25 chars)
    for i in range(25):
        keys.append(KeystrokeEvent(timestamp=105.1 + i * 0.15, category=KeyCategory.ALPHA, dwell_ms=60.0, flight_ms=90.0))
    # Correction burst: 3 consecutive backspaces + 1 delete later
    keys.append(KeystrokeEvent(timestamp=112.0, category=KeyCategory.BACKSPACE, dwell_ms=90.0, flight_ms=200.0))
    keys.append(KeystrokeEvent(timestamp=112.2, category=KeyCategory.BACKSPACE, dwell_ms=95.0, flight_ms=110.0))
    keys.append(KeystrokeEvent(timestamp=112.4, category=KeyCategory.BACKSPACE, dwell_ms=92.0, flight_ms=105.0))
    keys.append(KeystrokeEvent(timestamp=116.0, category=KeyCategory.DELETE, dwell_ms=100.0, flight_ms=3500.0))

    feat = extractor.extract_window(
        session_id="s1",
        window_start=100.0,
        window_end=130.0,
        keystrokes=keys,
        mouse_moves=[],
        mouse_clicks=[],
        audio_frames=[],
    )
    assert feat.keystroke_count == 34
    assert feat.alpha_count == 30
    assert feat.wpm_std > 0.0
    assert feat.wpm_cv > 0.0
    assert feat.backspace_count == 3
    assert feat.delete_count == 1
    assert feat.correction_burst_count == 1
    assert feat.typing_pause_count == 2  # 108.7->112.0 (3.3s) and 112.4->116.0 (3.6s) > 2.0s
    assert math.isclose(feat.error_rate, 4.0 / 34.0, rel_tol=1e-5)


def test_mouse_jerk_distinguishes_smooth_vs_jerky_motion() -> None:
    extractor = FeatureExtractor()
    # Smooth linear motion across 2 seconds (100 samples)
    smooth_moves = [
        MouseMoveEvent(timestamp=100.0 + i * 0.02, x=100.0 + i * 5.0, y=200.0 + i * 2.0)
        for i in range(100)
    ]
    # Jerky oscillating motion across 2 seconds
    jerky_moves = [
        MouseMoveEvent(
            timestamp=100.0 + i * 0.02,
            x=100.0 + i * 5.0 + (25.0 if i % 2 == 0 else -25.0),
            y=200.0 + i * 2.0 + (-20.0 if i % 3 == 0 else 20.0),
        )
        for i in range(100)
    ]

    smooth_feat = extractor.extract_window("s1", 100.0, 110.0, [], smooth_moves, [], [])
    jerky_feat = extractor.extract_window("s1", 100.0, 110.0, [], jerky_moves, [], [])

    assert jerky_feat.mouse_jerk_mean > smooth_feat.mouse_jerk_mean * 10.0
    assert jerky_feat.mouse_normalized_jerk > smooth_feat.mouse_normalized_jerk
    assert jerky_feat.mouse_tortuosity > smooth_feat.mouse_tortuosity


def test_rage_click_detection_and_audio_pressure() -> None:
    extractor = FeatureExtractor()
    clicks = [
        # 4 rapid clicks within 15px and 0.6s -> 1 rage click burst of size 4
        MouseClickEvent(timestamp=101.0, x=500.0, y=300.0, pressed=True),
        MouseClickEvent(timestamp=101.1, x=500.0, y=300.0, pressed=False),
        MouseClickEvent(timestamp=101.2, x=505.0, y=302.0, pressed=True),
        MouseClickEvent(timestamp=101.4, x=498.0, y=304.0, pressed=True),
        MouseClickEvent(timestamp=101.6, x=502.0, y=299.0, pressed=True),
        # 1 isolated normal click far away
        MouseClickEvent(timestamp=105.0, x=100.0, y=100.0, pressed=True),
    ]
    keys = [
        KeystrokeEvent(timestamp=102.0, category=KeyCategory.ALPHA, dwell_ms=70.0),
        KeystrokeEvent(timestamp=103.0, category=KeyCategory.ALPHA, dwell_ms=75.0),
    ]
    audio = [
        AudioEnvelopeFrame(timestamp=100.5, rms_db=-55.0, peak_db=-50.0),
        AudioEnvelopeFrame(timestamp=101.0, rms_db=-55.0, peak_db=-50.0),
        AudioEnvelopeFrame(timestamp=102.0, rms_db=-20.0, peak_db=-12.0),  # Loud keystroke impact
        AudioEnvelopeFrame(timestamp=103.0, rms_db=-50.0, peak_db=-46.0),  # Quiet keystroke
    ]

    feat = extractor.extract_window("s1", 100.0, 110.0, keys, [], clicks, audio)
    assert feat.click_count == 5  # ignores pressed=False
    assert feat.rage_click_events == 1
    assert feat.max_click_burst == 4
    assert feat.typing_audio_rms_max_db == -20.0
    assert feat.high_impact_keystroke_ratio == 0.5
    assert feat.modality_switch_count >= 2
