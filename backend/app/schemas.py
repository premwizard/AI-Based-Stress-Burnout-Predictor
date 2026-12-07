"""Strict Pydantic v2 schemas for privacy-safe telemetry, features, and ML labels."""

from __future__ import annotations

from enum import Enum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class KeyCategory(str, Enum):
    """Abstract key classes; raw character identities are never stored."""

    ALPHA = "ALPHA"
    DIGIT = "DIGIT"
    SPACE = "SPACE"
    BACKSPACE = "BACKSPACE"
    DELETE = "DELETE"
    ENTER = "ENTER"
    NAVIGATION = "NAVIGATION"
    MODIFIER = "MODIFIER"
    FUNCTION = "FUNCTION"
    PUNCTUATION = "PUNCTUATION"
    OTHER = "OTHER"


class KeystrokeEvent(BaseModel):
    """Privacy-safe keystroke timing event (no character text)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp: float = Field(..., ge=0.0)
    category: KeyCategory
    dwell_ms: float | None = Field(default=None, ge=0.0, le=30000.0)
    flight_ms: float | None = Field(default=None, ge=0.0, le=300000.0)


class MouseMoveEvent(BaseModel):
    """Mouse pointer coordinate sample."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp: float = Field(..., ge=0.0)
    x: float
    y: float


class MouseClickEvent(BaseModel):
    """Mouse button click event."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp: float = Field(..., ge=0.0)
    x: float
    y: float
    button: Literal["left", "right", "middle", "other"] = "left"
    pressed: bool = True


class AudioEnvelopeFrame(BaseModel):
    """Short-window audio energy summary extracted in RAM (never raw PCM)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp: float = Field(..., ge=0.0)
    rms_db: float = Field(..., ge=-120.0, le=20.0)
    peak_db: float = Field(..., ge=-120.0, le=20.0)
    spectral_flux: float = Field(default=0.0, ge=0.0)


class BehavioralFeatureWindow(BaseModel):
    """Engineered behavioral feature vector for one sliding time window."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=1)
    user_id: str = Field(default="default", min_length=1)
    window_start: float = Field(..., ge=0.0)
    window_end: float = Field(..., ge=0.0)
    window_duration_s: float = Field(..., gt=0.0)

    # Typing speed & variation
    keystroke_count: int = Field(default=0, ge=0)
    alpha_count: int = Field(default=0, ge=0)
    estimated_wpm: float = Field(default=0.0, ge=0.0)
    wpm_std: float = Field(default=0.0, ge=0.0)
    wpm_cv: float = Field(default=0.0, ge=0.0)
    dwell_mean_ms: float = Field(default=0.0, ge=0.0)
    dwell_std_ms: float = Field(default=0.0, ge=0.0)
    dwell_p95_ms: float = Field(default=0.0, ge=0.0)
    flight_mean_ms: float = Field(default=0.0, ge=0.0)
    flight_std_ms: float = Field(default=0.0, ge=0.0)
    flight_cv: float = Field(default=0.0, ge=0.0)
    typing_pause_count: int = Field(default=0, ge=0)

    # Error patterns
    backspace_count: int = Field(default=0, ge=0)
    delete_count: int = Field(default=0, ge=0)
    error_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    correction_burst_count: int = Field(default=0, ge=0)

    # Mouse kinematics & jerkiness
    mouse_move_count: int = Field(default=0, ge=0)
    mouse_distance_px: float = Field(default=0.0, ge=0.0)
    mouse_displacement_px: float = Field(default=0.0, ge=0.0)
    mouse_tortuosity: float = Field(default=1.0, ge=1.0)
    mouse_velocity_mean: float = Field(default=0.0, ge=0.0)
    mouse_velocity_std: float = Field(default=0.0, ge=0.0)
    mouse_velocity_max: float = Field(default=0.0, ge=0.0)
    mouse_accel_mean: float = Field(default=0.0, ge=0.0)
    mouse_accel_std: float = Field(default=0.0, ge=0.0)
    mouse_jerk_mean: float = Field(default=0.0, ge=0.0)
    mouse_jerk_p95: float = Field(default=0.0, ge=0.0)
    mouse_normalized_jerk: float = Field(default=0.0, ge=0.0)

    # Rage clicks & click dynamics
    click_count: int = Field(default=0, ge=0)
    click_rate_per_sec: float = Field(default=0.0, ge=0.0)
    rage_click_events: int = Field(default=0, ge=0)
    max_click_burst: int = Field(default=0, ge=0)

    # Idle vs productivity time
    active_seconds: float = Field(default=0.0, ge=0.0)
    idle_seconds: float = Field(default=0.0, ge=0.0)
    active_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    longest_idle_streak_s: float = Field(default=0.0, ge=0.0)
    modality_switch_count: int = Field(default=0, ge=0)

    # Pressure typing (audio)
    audio_sample_count: int = Field(default=0, ge=0)
    typing_audio_rms_mean_db: float = Field(default=-90.0)
    typing_audio_rms_max_db: float = Field(default=-90.0)
    typing_audio_peak_over_ambient_db: float = Field(default=0.0, ge=0.0)
    high_impact_keystroke_ratio: float = Field(default=0.0, ge=0.0, le=1.0)


class SessionLabel(BaseModel):
    """Ground-truth self-report or calibration task label for supervised ML."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=1)
    user_id: str = Field(default="default", min_length=1)
    timestamp: float = Field(..., ge=0.0)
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


class SessionRecord(BaseModel):
    """Metadata for a telemetry capture session."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=1)
    user_id: str = Field(default="default", min_length=1)
    started_at: float = Field(..., ge=0.0)
    ended_at: float | None = Field(default=None, ge=0.0)
    task_type: str = Field(default="other")
    is_active: bool = True


class CollectorStatus(BaseModel):
    """Live runtime status of the desktop telemetry collector."""

    model_config = ConfigDict(extra="forbid")

    running: bool
    paused: bool
    auto_paused_reason: str | None = None
    audio_enabled: bool
    session_id: str | None = None
    buffered_keystrokes: int = 0
    buffered_mouse_moves: int = 0
    buffered_clicks: int = 0
    buffered_audio_frames: int = 0
