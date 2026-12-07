"""Pure, deterministic sliding-window feature extractor for behavioral telemetry."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.signal import savgol_filter

from app.config import AppSettings, settings as default_settings
from app.schemas import (
    AudioEnvelopeFrame,
    BehavioralFeatureWindow,
    KeyCategory,
    KeystrokeEvent,
    MouseClickEvent,
    MouseMoveEvent,
)

_TYPING_CONTENT_CATEGORIES = frozenset(
    {
        KeyCategory.ALPHA,
        KeyCategory.DIGIT,
        KeyCategory.SPACE,
        KeyCategory.PUNCTUATION,
    }
)
_ERROR_CATEGORIES = frozenset({KeyCategory.BACKSPACE, KeyCategory.DELETE})


class FeatureExtractor:
    """Computes BehavioralFeatureWindow vectors from raw privacy-safe telemetry events."""

    def __init__(self, settings: AppSettings = default_settings) -> None:
        self.settings = settings

    def extract_window(
        self,
        session_id: str,
        window_start: float,
        window_end: float,
        keystrokes: Sequence[KeystrokeEvent],
        mouse_moves: Sequence[MouseMoveEvent],
        mouse_clicks: Sequence[MouseClickEvent],
        audio_frames: Sequence[AudioEnvelopeFrame],
        user_id: str = "default",
    ) -> BehavioralFeatureWindow:
        """Compute all behavioral features for [window_start, window_end]."""
        duration_s = max(window_end - window_start, 1e-3)

        keys = sorted(
            (k for k in keystrokes if window_start <= k.timestamp <= window_end),
            key=lambda e: e.timestamp,
        )
        moves = sorted(
            (m for m in mouse_moves if window_start <= m.timestamp <= window_end),
            key=lambda e: e.timestamp,
        )
        clicks = sorted(
            (c for c in mouse_clicks if window_start <= c.timestamp <= window_end and c.pressed),
            key=lambda e: e.timestamp,
        )

        typing_stats = self._extract_typing_features(keys, window_start, window_end, duration_s)
        mouse_stats = self._extract_mouse_kinematics(moves)
        click_stats = self._extract_click_features(clicks, duration_s)
        idle_stats = self._extract_idle_and_switching(keys, moves, clicks, window_start, window_end, duration_s)
        audio_stats = self._extract_audio_pressure(keys, audio_frames)

        return BehavioralFeatureWindow(
            session_id=session_id,
            user_id=user_id,
            window_start=window_start,
            window_end=window_end,
            window_duration_s=duration_s,
            **typing_stats,
            **mouse_stats,
            **click_stats,
            **idle_stats,
            **audio_stats,
        )

    def _extract_typing_features(
        self,
        keys: list[KeystrokeEvent],
        window_start: float,
        window_end: float,
        duration_s: float,
    ) -> dict[str, float | int]:
        keystroke_count = len(keys)
        alpha_count = sum(1 for k in keys if k.category == KeyCategory.ALPHA)
        content_keys = [k for k in keys if k.category in _TYPING_CONTENT_CATEGORIES]
        estimated_wpm = (len(content_keys) / 5.0) / (duration_s / 60.0) if content_keys else 0.0

        # Sub-bucket WPM variance across active typing buckets
        bucket_s = self.settings.wpm_sub_bucket_seconds
        num_buckets = max(1, int(math.ceil(duration_s / bucket_s)))
        bucket_counts = [0] * num_buckets
        for k in content_keys:
            idx = min(num_buckets - 1, max(0, int((k.timestamp - window_start) / bucket_s)))
            bucket_counts[idx] += 1
        active_bucket_wpms = [
            (count / 5.0) / (bucket_s / 60.0) for count in bucket_counts if count > 0
        ]
        if len(active_bucket_wpms) >= 2:
            wpm_arr = np.asarray(active_bucket_wpms, dtype=np.float64)
            wpm_std = float(np.std(wpm_arr))
            wpm_mean_active = float(np.mean(wpm_arr))
            wpm_cv = wpm_std / wpm_mean_active if wpm_mean_active > 1e-6 else 0.0
        else:
            wpm_std = 0.0
            wpm_cv = 0.0

        dwells = np.asarray([k.dwell_ms for k in keys if k.dwell_ms is not None], dtype=np.float64)
        flights = np.asarray([k.flight_ms for k in keys if k.flight_ms is not None], dtype=np.float64)

        dwell_mean = float(np.mean(dwells)) if dwells.size > 0 else 0.0
        dwell_std = float(np.std(dwells)) if dwells.size > 0 else 0.0
        dwell_p95 = float(np.percentile(dwells, 95)) if dwells.size > 0 else 0.0

        flight_mean = float(np.mean(flights)) if flights.size > 0 else 0.0
        flight_std = float(np.std(flights)) if flights.size > 0 else 0.0
        flight_cv = flight_std / flight_mean if flight_mean > 1e-6 else 0.0

        # Pause count from inter-keystroke timestamp gaps inside the window
        pause_thresh_s = self.settings.typing_pause_threshold_seconds
        typing_pause_count = 0
        for i in range(1, len(keys)):
            if (keys[i].timestamp - keys[i - 1].timestamp) >= pause_thresh_s:
                typing_pause_count += 1

        # Error patterns & contiguous correction bursts (>=2 error keys)
        backspace_count = sum(1 for k in keys if k.category == KeyCategory.BACKSPACE)
        delete_count = sum(1 for k in keys if k.category == KeyCategory.DELETE)
        error_rate = min(1.0, (backspace_count + delete_count) / max(keystroke_count, 1)) if keystroke_count > 0 else 0.0

        correction_burst_count = 0
        run_len = 0
        for k in keys:
            if k.category in _ERROR_CATEGORIES:
                run_len += 1
            else:
                if run_len >= 2:
                    correction_burst_count += 1
                run_len = 0
        if run_len >= 2:
            correction_burst_count += 1

        return {
            "keystroke_count": keystroke_count,
            "alpha_count": alpha_count,
            "estimated_wpm": estimated_wpm,
            "wpm_std": wpm_std,
            "wpm_cv": wpm_cv,
            "dwell_mean_ms": dwell_mean,
            "dwell_std_ms": dwell_std,
            "dwell_p95_ms": dwell_p95,
            "flight_mean_ms": flight_mean,
            "flight_std_ms": flight_std,
            "flight_cv": flight_cv,
            "typing_pause_count": typing_pause_count,
            "backspace_count": backspace_count,
            "delete_count": delete_count,
            "error_rate": error_rate,
            "correction_burst_count": correction_burst_count,
        }

    def _extract_mouse_kinematics(self, moves: list[MouseMoveEvent]) -> dict[str, float | int]:
        if len(moves) < 2:
            return {
                "mouse_move_count": len(moves),
                "mouse_distance_px": 0.0,
                "mouse_displacement_px": 0.0,
                "mouse_tortuosity": 1.0,
                "mouse_velocity_mean": 0.0,
                "mouse_velocity_std": 0.0,
                "mouse_velocity_max": 0.0,
                "mouse_accel_mean": 0.0,
                "mouse_accel_std": 0.0,
                "mouse_jerk_mean": 0.0,
                "mouse_jerk_p95": 0.0,
                "mouse_normalized_jerk": 0.0,
            }

        # Deduplicate strictly identical timestamps while preserving final position
        dedup_t: list[float] = []
        dedup_x: list[float] = []
        dedup_y: list[float] = []
        for m in moves:
            if dedup_t and m.timestamp <= dedup_t[-1] + 1e-6:
                dedup_x[-1] = m.x
                dedup_y[-1] = m.y
            else:
                dedup_t.append(m.timestamp)
                dedup_x.append(m.x)
                dedup_y.append(m.y)

        if len(dedup_t) < 2:
            return {
                "mouse_move_count": len(moves),
                "mouse_distance_px": 0.0,
                "mouse_displacement_px": 0.0,
                "mouse_tortuosity": 1.0,
                "mouse_velocity_mean": 0.0,
                "mouse_velocity_std": 0.0,
                "mouse_velocity_max": 0.0,
                "mouse_accel_mean": 0.0,
                "mouse_accel_std": 0.0,
                "mouse_jerk_mean": 0.0,
                "mouse_jerk_p95": 0.0,
                "mouse_normalized_jerk": 0.0,
            }

        t_arr = np.asarray(dedup_t, dtype=np.float64)
        x_arr = np.asarray(dedup_x, dtype=np.float64)
        y_arr = np.asarray(dedup_y, dtype=np.float64)

        dx = np.diff(x_arr)
        dy = np.diff(y_arr)
        dt_raw = np.maximum(np.diff(t_arr), 1e-4)
        step_dists = np.hypot(dx, dy)
        total_dist = float(np.sum(step_dists))
        displacement = float(math.hypot(x_arr[-1] - x_arr[0], y_arr[-1] - y_arr[0]))
        tortuosity = max(1.0, total_dist / max(displacement, 1.0)) if total_dist > 0.0 else 1.0

        span_t = float(t_arr[-1] - t_arr[0])
        if len(dedup_t) < self.settings.mouse_min_points_for_jerk or span_t < 0.1:
            speeds = step_dists / dt_raw
            return {
                "mouse_move_count": len(moves),
                "mouse_distance_px": total_dist,
                "mouse_displacement_px": displacement,
                "mouse_tortuosity": tortuosity,
                "mouse_velocity_mean": float(np.mean(speeds)),
                "mouse_velocity_std": float(np.std(speeds)),
                "mouse_velocity_max": float(np.max(speeds)),
                "mouse_accel_mean": 0.0,
                "mouse_accel_std": 0.0,
                "mouse_jerk_mean": 0.0,
                "mouse_jerk_p95": 0.0,
                "mouse_normalized_jerk": 0.0,
            }

        # Resample to uniform grid and compute smoothed derivatives via Savitzky-Golay
        dt = 1.0 / self.settings.mouse_resample_hz
        n_grid = max(int(round(span_t / dt)) + 1, 7)
        n_grid = min(n_grid, 5000)
        t_grid = np.linspace(t_arr[0], t_arr[-1], n_grid)
        dt_eff = float(t_grid[1] - t_grid[0])

        x_grid = np.interp(t_grid, t_arr, x_arr)
        y_grid = np.interp(t_grid, t_arr, y_arr)

        sg_window = min(9, n_grid if n_grid % 2 == 1 else n_grid - 1)
        sg_window = max(sg_window, 5)

        vx = savgol_filter(x_grid, window_length=sg_window, polyorder=3, deriv=1, delta=dt_eff)
        vy = savgol_filter(y_grid, window_length=sg_window, polyorder=3, deriv=1, delta=dt_eff)
        ax = savgol_filter(x_grid, window_length=sg_window, polyorder=3, deriv=2, delta=dt_eff)
        ay = savgol_filter(y_grid, window_length=sg_window, polyorder=3, deriv=2, delta=dt_eff)
        jx = savgol_filter(x_grid, window_length=sg_window, polyorder=3, deriv=3, delta=dt_eff)
        jy = savgol_filter(y_grid, window_length=sg_window, polyorder=3, deriv=3, delta=dt_eff)

        vel = np.hypot(vx, vy)
        acc = np.hypot(ax, ay)
        jerk = np.hypot(jx, jy)

        # Normalized dimensionless jerk: sqrt(0.5 * integral(j^2 dt) * T^5 / D^2)
        if total_dist > 1.0:
            integrated_sq_jerk = float(np.sum(np.square(jerk)) * dt_eff)
            norm_jerk = math.sqrt(max(0.0, 0.5 * integrated_sq_jerk * (span_t**5) / (total_dist**2)))
        else:
            norm_jerk = 0.0

        return {
            "mouse_move_count": len(moves),
            "mouse_distance_px": total_dist,
            "mouse_displacement_px": displacement,
            "mouse_tortuosity": tortuosity,
            "mouse_velocity_mean": float(np.mean(vel)),
            "mouse_velocity_std": float(np.std(vel)),
            "mouse_velocity_max": float(np.max(vel)),
            "mouse_accel_mean": float(np.mean(acc)),
            "mouse_accel_std": float(np.std(acc)),
            "mouse_jerk_mean": float(np.mean(jerk)),
            "mouse_jerk_p95": float(np.percentile(jerk, 95)),
            "mouse_normalized_jerk": norm_jerk,
        }

    def _extract_click_features(
        self,
        clicks: list[MouseClickEvent],
        duration_s: float,
    ) -> dict[str, float | int]:
        click_count = len(clicks)
        click_rate = click_count / duration_s if duration_s > 0 else 0.0
        if click_count == 0:
            return {
                "click_count": 0,
                "click_rate_per_sec": 0.0,
                "rage_click_events": 0,
                "max_click_burst": 0,
            }

        win_s = self.settings.rage_click_window_seconds
        radius_px = self.settings.rage_click_radius_px
        min_count = self.settings.rage_click_min_count

        max_burst = 1
        rage_events = 0
        i = 0
        while i < click_count:
            anchor = clicks[i]
            j = i + 1
            cluster_count = 1
            while j < click_count and (clicks[j].timestamp - anchor.timestamp) <= win_s:
                dist = math.hypot(clicks[j].x - anchor.x, clicks[j].y - anchor.y)
                if dist <= radius_px:
                    cluster_count += 1
                j += 1
            max_burst = max(max_burst, cluster_count)
            if cluster_count >= min_count:
                rage_events += 1
                # Advance past this burst so one burst is counted once
                i = j
            else:
                i += 1

        return {
            "click_count": click_count,
            "click_rate_per_sec": click_rate,
            "rage_click_events": rage_events,
            "max_click_burst": max_burst,
        }

    def _extract_idle_and_switching(
        self,
        keys: list[KeystrokeEvent],
        moves: list[MouseMoveEvent],
        clicks: list[MouseClickEvent],
        window_start: float,
        window_end: float,
        duration_s: float,
    ) -> dict[str, float | int]:
        events: list[tuple[float, str]] = []
        events.extend((k.timestamp, "keyboard") for k in keys)
        events.extend((m.timestamp, "mouse") for m in moves)
        events.extend((c.timestamp, "mouse") for c in clicks)

        if not events:
            return {
                "active_seconds": 0.0,
                "idle_seconds": duration_s,
                "active_ratio": 0.0,
                "longest_idle_streak_s": duration_s,
                "modality_switch_count": 0,
            }

        events.sort(key=lambda item: item[0])

        # Count unique 1-second active buckets capped at window duration
        active_bins = {int(math.floor(ts - window_start)) for ts, _ in events}
        active_seconds = min(duration_s, float(len(active_bins)))
        idle_seconds = max(0.0, duration_s - active_seconds)
        active_ratio = min(1.0, active_seconds / duration_s)

        longest_gap = max(events[0][0] - window_start, window_end - events[-1][0])
        switches = 0
        for idx in range(1, len(events)):
            gap = events[idx][0] - events[idx - 1][0]
            if gap > longest_gap:
                longest_gap = gap
            if events[idx][1] != events[idx - 1][1]:
                switches += 1

        return {
            "active_seconds": active_seconds,
            "idle_seconds": idle_seconds,
            "active_ratio": active_ratio,
            "longest_idle_streak_s": max(0.0, longest_gap),
            "modality_switch_count": switches,
        }

    def _extract_audio_pressure(
        self,
        keys: list[KeystrokeEvent],
        audio_frames: Sequence[AudioEnvelopeFrame],
    ) -> dict[str, float | int]:
        if not audio_frames:
            return {
                "audio_sample_count": 0,
                "typing_audio_rms_mean_db": -90.0,
                "typing_audio_rms_max_db": -90.0,
                "typing_audio_peak_over_ambient_db": 0.0,
                "high_impact_keystroke_ratio": 0.0,
            }

        sorted_audio = sorted(audio_frames, key=lambda f: f.timestamp)
        audio_ts = np.asarray([f.timestamp for f in sorted_audio], dtype=np.float64)
        audio_rms = np.asarray([f.rms_db for f in sorted_audio], dtype=np.float64)
        audio_peak = np.asarray([f.peak_db for f in sorted_audio], dtype=np.float64)

        ambient_db = float(np.percentile(audio_rms, 20))
        corr_s = self.settings.audio_key_correlation_ms / 1000.0
        impact_offset = self.settings.audio_high_impact_db_offset

        if not keys:
            return {
                "audio_sample_count": len(sorted_audio),
                "typing_audio_rms_mean_db": float(np.mean(audio_rms)),
                "typing_audio_rms_max_db": float(np.max(audio_rms)),
                "typing_audio_peak_over_ambient_db": max(0.0, float(np.mean(audio_peak) - ambient_db)),
                "high_impact_keystroke_ratio": 0.0,
            }

        key_rms_vals: list[float] = []
        key_peak_deltas: list[float] = []
        high_impact_count = 0

        for k in keys:
            lo = int(np.searchsorted(audio_ts, k.timestamp - corr_s, side="left"))
            hi = int(np.searchsorted(audio_ts, k.timestamp + corr_s, side="right"))
            if hi > lo:
                rms_max = float(np.max(audio_rms[lo:hi]))
                peak_max = float(np.max(audio_peak[lo:hi]))
                delta = max(0.0, peak_max - ambient_db)
                key_rms_vals.append(rms_max)
                key_peak_deltas.append(delta)
                if delta >= impact_offset:
                    high_impact_count += 1

        if not key_rms_vals:
            return {
                "audio_sample_count": len(sorted_audio),
                "typing_audio_rms_mean_db": float(np.mean(audio_rms)),
                "typing_audio_rms_max_db": float(np.max(audio_rms)),
                "typing_audio_peak_over_ambient_db": 0.0,
                "high_impact_keystroke_ratio": 0.0,
            }

        return {
            "audio_sample_count": len(sorted_audio),
            "typing_audio_rms_mean_db": float(np.mean(key_rms_vals)),
            "typing_audio_rms_max_db": float(np.max(key_rms_vals)),
            "typing_audio_peak_over_ambient_db": float(np.mean(key_peak_deltas)),
            "high_impact_keystroke_ratio": min(1.0, high_impact_count / len(key_rms_vals)),
        }
