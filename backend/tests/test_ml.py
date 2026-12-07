"""Tests for Pure ML LightGBM training, GroupKFold validation, Optuna tuning, and SHAP."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.features.extractor import FeatureExtractor
from app.ml.dataset import TARGET_NAMES, generate_demo_training_dataframe
from app.ml.predictor import StressBurnoutPredictor
from app.ml.trainer import StressBurnoutTrainer
from app.schemas import KeyCategory, KeystrokeEvent, MouseClickEvent, MouseMoveEvent


def test_trainer_fits_evaluates_and_predicts_with_shap(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    df = generate_demo_training_dataframe(n_sessions=12, windows_per_session=15, seed=123)

    trainer = StressBurnoutTrainer(model_dir=model_dir)
    report = trainer.train(df=df, use_optuna=False, is_demo_bootstrap=True)

    assert report.sample_count == 180
    assert report.session_count == 12
    assert report.cv_strategy.startswith("GroupKFold")
    assert {m.target for m in report.metrics} == set(TARGET_NAMES)
    # Verify genuine predictive learning (R2 > 0.5 on clean behavioral patterns)
    for m in report.metrics:
        assert m.mae < 15.0
        assert m.r2 > 0.5

    predictor = StressBurnoutPredictor(model_dir=model_dir)
    assert predictor.is_loaded is True

    extractor = FeatureExtractor()
    stressed_window = extractor.extract_window(
        session_id="eval_1",
        window_start=100.0,
        window_end=130.0,
        keystrokes=[
            KeystrokeEvent(timestamp=101.0 + i * 0.2, category=KeyCategory.BACKSPACE, dwell_ms=95.0, flight_ms=110.0)
            for i in range(15)
        ],
        mouse_moves=[
            MouseMoveEvent(
                timestamp=102.0 + i * 0.02,
                x=200.0 + (40.0 if i % 2 == 0 else -40.0),
                y=200.0 + i * 3.0,
            )
            for i in range(60)
        ],
        mouse_clicks=[
            MouseClickEvent(timestamp=104.0 + i * 0.15, x=500.0, y=500.0, pressed=True)
            for i in range(5)
        ],
        audio_frames=[],
    )

    pred = predictor.predict(stressed_window, top_k=5)
    assert pred is not None
    assert 0.0 <= pred.stress_level <= 100.0
    assert 0.0 <= pred.burnout_risk <= 100.0
    assert 0.0 <= pred.mental_fatigue <= 100.0
    assert 0.0 <= pred.productivity_score <= 100.0
    assert len(pred.top_drivers) > 0


def test_trainer_rejects_too_few_samples(tmp_path: Path) -> None:
    df = generate_demo_training_dataframe(n_sessions=1, windows_per_session=5)
    trainer = StressBurnoutTrainer(model_dir=tmp_path / "models")
    with pytest.raises(ValueError, match="at least 12"):
        trainer.train(df=df)


def test_trainer_optuna_tuning_path(tmp_path: Path) -> None:
    df = generate_demo_training_dataframe(n_sessions=4, windows_per_session=15, seed=7)
    trainer = StressBurnoutTrainer(model_dir=tmp_path / "models")
    report = trainer.train(df=df, use_optuna=True, n_trials=2, is_demo_bootstrap=True)
    assert report.optuna_trials == 2
    assert (tmp_path / "models" / "bundle.joblib").exists()
    assert (tmp_path / "models" / "metadata.json").exists()
