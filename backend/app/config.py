"""Centralized configuration for telemetry collection, feature extraction, and storage."""

from __future__ import annotations

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


class AppSettings(BaseSettings):
    """Application settings loaded from environment variables or defaults."""

    model_config = SettingsConfigDict(
        env_prefix="STRESS_AI_",
        env_file=".env",
        extra="ignore",
    )

    # Storage paths
    data_dir: Path = Field(default=DEFAULT_DATA_DIR)
    sqlite_filename: str = Field(default="telemetry.db")
    dataset_filename: str = Field(default="training_windows.parquet")
    model_dir_name: str = Field(default="models")

    # Sliding-window feature extraction
    window_seconds: float = Field(default=30.0, gt=1.0)
    window_step_seconds: float = Field(default=15.0, gt=0.5)
    typing_pause_threshold_seconds: float = Field(default=2.0, gt=0.1)
    wpm_sub_bucket_seconds: float = Field(default=5.0, gt=0.5)

    # Mouse kinematics & rage-click detection
    mouse_resample_hz: float = Field(default=50.0, gt=5.0)
    mouse_min_points_for_jerk: int = Field(default=7, ge=5)
    rage_click_min_count: int = Field(default=3, ge=2)
    rage_click_radius_px: float = Field(default=30.0, gt=1.0)
    rage_click_window_seconds: float = Field(default=1.0, gt=0.05)

    # Audio pressure monitoring (RAM-only envelope extraction)
    audio_sample_rate: int = Field(default=16000, ge=8000)
    audio_block_size: int = Field(default=320, ge=64)  # 20ms frames at 16kHz
    audio_key_correlation_ms: float = Field(default=80.0, gt=5.0)
    audio_high_impact_db_offset: float = Field(default=12.0, gt=1.0)
    audio_retention_seconds: float = Field(default=120.0, gt=5.0)

    # Privacy & buffer limits
    max_buffer_events: int = Field(default=50000, ge=1000)
    sensitive_window_keywords: tuple[str, ...] = (
        "password",
        "1password",
        "bitwarden",
        "lastpass",
        "keepass",
        "incognito",
        "inprivate",
        "private browsing",
        "windows security",
        "credential",
    )

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / self.sqlite_filename

    @property
    def dataset_path(self) -> Path:
        return self.data_dir / self.dataset_filename

    @property
    def model_dir(self) -> Path:
        return self.data_dir / self.model_dir_name

    def ensure_directories(self) -> None:
        """Create local data and model directories if missing."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)


settings = AppSettings()
