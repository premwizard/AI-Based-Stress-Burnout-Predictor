"""ML dataset preparation, feature schema alignment, and optional demo bootstrap generator."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from app.schemas import BehavioralFeatureWindow
from app.storage.database import FEATURE_COLUMNS

FEATURE_NAMES: tuple[str, ...] = FEATURE_COLUMNS

TARGET_NAMES: tuple[str, ...] = (
    "stress_level",
    "burnout_risk",
    "mental_fatigue",
    "productivity_score",
)


def windows_to_dataframe(windows: Sequence[BehavioralFeatureWindow]) -> pd.DataFrame:
    """Convert BehavioralFeatureWindow objects into a feature matrix DataFrame."""
    if not windows:
        return pd.DataFrame(columns=list(FEATURE_NAMES))
    rows = [{col: getattr(w, col) for col in FEATURE_NAMES} for w in windows]
    return pd.DataFrame(rows, columns=list(FEATURE_NAMES)).astype(np.float64)


def load_training_dataframe(parquet_path: Path) -> pd.DataFrame:
    """Load and validate a labeled Parquet dataset."""
    if not parquet_path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(parquet_path)
    if df.empty:
        return df
    required = set(FEATURE_NAMES) | set(TARGET_NAMES)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Training dataset missing required columns: {sorted(missing)}")
    return df


def generate_demo_training_dataframe(
    n_sessions: int = 12,
    windows_per_session: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate realistic behavioral windows across distinct cognitive states
    strictly for pipeline testing or explicit user-triggered demo bootstrapping.
    """
    rng = np.random.default_rng(seed)
    records: list[dict[str, float | str]] = []

    for s_idx in range(n_sessions):
        session_id = f"demo_session_{s_idx + 1}"
        # Vary latent cognitive load across sessions (correlated + independent burnout load)
        base_stress = rng.uniform(10.0, 90.0)
        base_fatigue = float(np.clip(0.55 * base_stress + rng.uniform(5.0, 45.0), 10.0, 90.0))
        chronic_load = 0.5 * base_stress + 0.5 * base_fatigue

        for w_idx in range(windows_per_session):
            # Gradual fatigue accumulation across a session
            fatigue = float(np.clip(base_fatigue + w_idx * 0.45 + rng.normal(0.0, 3.0), 0.0, 100.0))
            stress = float(np.clip(base_stress + rng.normal(0.0, 4.0), 0.0, 100.0))
            burnout = float(np.clip(chronic_load + w_idx * 0.35 + rng.normal(0.0, 3.0), 0.0, 100.0))
            productivity = float(
                np.clip(
                    92.0 - 0.42 * stress - 0.38 * fatigue + rng.normal(0.0, 5.0),
                    5.0,
                    98.0,
                )
            )

            s_norm = stress / 100.0
            f_norm = fatigue / 100.0
            p_norm = productivity / 100.0

            wpm = float(np.clip(72.0 * p_norm + 22.0 - 12.0 * f_norm + rng.normal(0, 4), 8.0, 120.0))
            wpm_std = float(np.clip(4.0 + 18.0 * s_norm + rng.normal(0, 1.5), 0.5, 35.0))
            error_rate = float(np.clip(0.02 + 0.14 * s_norm + 0.08 * f_norm + rng.normal(0, 0.015), 0.0, 0.45))
            keystroke_count = int(np.clip(wpm * 2.4 + rng.normal(0, 8), 10, 320))
            backspace_count = int(round(keystroke_count * error_rate * 0.85))
            delete_count = int(round(keystroke_count * error_rate * 0.15))

            dwell_mean = float(np.clip(78.0 + 45.0 * f_norm + rng.normal(0, 6), 40.0, 220.0))
            flight_mean = float(np.clip(110.0 + 160.0 * f_norm - 35.0 * s_norm + rng.normal(0, 12), 45.0, 450.0))
            jerk_mean = float(np.clip(450.0 + 4200.0 * (s_norm**1.4) + rng.normal(0, 220), 80.0, 8000.0))
            rage_clicks = int(rng.poisson(lam=max(0.05, 2.2 * (s_norm**2))))
            active_ratio = float(np.clip(0.88 * p_norm + 0.12 - 0.25 * f_norm + rng.normal(0, 0.05), 0.1, 1.0))
            active_s = active_ratio * 30.0
            audio_rms = float(np.clip(-46.0 + 18.0 * s_norm + rng.normal(0, 2.5), -70.0, -10.0))

            records.append(
                {
                    "session_id": session_id,
                    "user_id": "demo_user",
                    "window_start": float(w_idx * 15.0),
                    "window_end": float(w_idx * 15.0 + 30.0),
                    "window_duration_s": 30.0,
                    "keystroke_count": float(keystroke_count),
                    "alpha_count": float(int(keystroke_count * 0.72)),
                    "estimated_wpm": wpm,
                    "wpm_std": wpm_std,
                    "wpm_cv": wpm_std / max(wpm, 1.0),
                    "dwell_mean_ms": dwell_mean,
                    "dwell_std_ms": dwell_mean * (0.14 + 0.22 * s_norm),
                    "dwell_p95_ms": dwell_mean * (1.3 + 0.35 * f_norm),
                    "flight_mean_ms": flight_mean,
                    "flight_std_ms": flight_mean * (0.2 + 0.45 * s_norm),
                    "flight_cv": 0.2 + 0.45 * s_norm,
                    "typing_pause_count": float(int(np.clip(rng.poisson(1.0 + 4.0 * f_norm), 0, 10))),
                    "backspace_count": float(backspace_count),
                    "delete_count": float(delete_count),
                    "error_rate": error_rate,
                    "correction_burst_count": float(int(np.clip(backspace_count // 3, 0, 15))),
                    "mouse_move_count": float(int(np.clip(60 + 180 * s_norm + rng.normal(0, 20), 10, 450))),
                    "mouse_distance_px": float(np.clip(900 + 3500 * s_norm + rng.normal(0, 300), 100, 9000)),
                    "mouse_displacement_px": float(np.clip(500 + 400 * p_norm + rng.normal(0, 100), 50, 2000)),
                    "mouse_tortuosity": float(np.clip(1.1 + 3.2 * s_norm + rng.normal(0, 0.25), 1.0, 8.0)),
                    "mouse_velocity_mean": float(np.clip(220 + 620 * s_norm + rng.normal(0, 50), 30, 1500)),
                    "mouse_velocity_std": float(np.clip(90 + 410 * s_norm + rng.normal(0, 35), 10, 900)),
                    "mouse_velocity_max": float(np.clip(500 + 1400 * s_norm + rng.normal(0, 100), 80, 3500)),
                    "mouse_accel_mean": float(np.clip(200 + 1400 * s_norm + rng.normal(0, 100), 20, 3000)),
                    "mouse_accel_std": float(np.clip(150 + 1100 * s_norm + rng.normal(0, 80), 15, 2500)),
                    "mouse_jerk_mean": jerk_mean,
                    "mouse_jerk_p95": jerk_mean * 2.3,
                    "mouse_normalized_jerk": float(np.clip(12.0 + 140.0 * s_norm + rng.normal(0, 10), 2.0, 300.0)),
                    "click_count": float(int(np.clip(4 + 14 * s_norm + rng.normal(0, 2), 0, 40))),
                    "click_rate_per_sec": float(np.clip((4 + 14 * s_norm) / 30.0, 0.0, 2.0)),
                    "rage_click_events": float(rage_clicks),
                    "max_click_burst": float(1 + rage_clicks * 3),
                    "active_seconds": active_s,
                    "idle_seconds": 30.0 - active_s,
                    "active_ratio": active_ratio,
                    "longest_idle_streak_s": float(np.clip((1.0 - active_ratio) * 18.0, 0.0, 29.0)),
                    "modality_switch_count": float(int(np.clip(2 + 12 * s_norm + rng.normal(0, 2), 0, 30))),
                    "audio_sample_count": 1500.0,
                    "typing_audio_rms_mean_db": audio_rms,
                    "typing_audio_rms_max_db": audio_rms + 8.0,
                    "typing_audio_peak_over_ambient_db": float(np.clip(4.0 + 18.0 * s_norm + rng.normal(0, 1.5), 0.0, 32.0)),
                    "high_impact_keystroke_ratio": float(np.clip(0.05 + 0.65 * s_norm + rng.normal(0, 0.06), 0.0, 1.0)),
                    "stress_level": stress,
                    "burnout_risk": burnout,
                    "mental_fatigue": fatigue,
                    "productivity_score": productivity,
                }
            )

    return pd.DataFrame(records)
