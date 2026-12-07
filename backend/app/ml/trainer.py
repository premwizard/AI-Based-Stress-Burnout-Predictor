"""Pure ML LightGBM training pipeline with GroupKFold CV and optional Optuna tuning."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from pydantic import BaseModel, ConfigDict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import RobustScaler

from app.ml.dataset import FEATURE_NAMES, TARGET_NAMES

optuna.logging.set_verbosity(optuna.logging.WARNING)


class TargetMetrics(BaseModel):
    """Cross-validation metrics for one prediction target."""

    model_config = ConfigDict(extra="forbid")

    target: str
    mae: float
    rmse: float
    r2: float


class ModelTrainingReport(BaseModel):
    """Summary of a completed Pure ML training run."""

    model_config = ConfigDict(extra="forbid")

    trained_at: float
    model_version: str
    sample_count: int
    session_count: int
    feature_count: int
    cv_strategy: str
    optuna_trials: int
    is_demo_bootstrap: bool
    metrics: list[TargetMetrics]
    artifact_path: str


class StressBurnoutTrainer:
    """Trains specialized LightGBM regressors for Stress, Burnout, Fatigue, and Productivity."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def train(
        self,
        df: pd.DataFrame,
        use_optuna: bool = False,
        n_trials: int = 12,
        is_demo_bootstrap: bool = False,
        random_state: int = 42,
    ) -> ModelTrainingReport:
        """Fit scaler + 4 LightGBM models with cross-validation and persist bundle."""
        if len(df) < 12:
            raise ValueError(
                f"Need at least 12 labeled behavioral windows to train ML models (got {len(df)})."
            )

        x_df = df[list(FEATURE_NAMES)].fillna(0.0).astype(np.float64)
        scaler = RobustScaler()
        x_scaled = scaler.fit_transform(x_df.to_numpy())

        groups = df["session_id"].astype(str).to_numpy() if "session_id" in df.columns else None
        unique_sessions = int(len(np.unique(groups))) if groups is not None else 1

        if groups is not None and unique_sessions >= 2:
            n_splits = min(5, unique_sessions)
            splitter = GroupKFold(n_splits=n_splits)
            splits = list(splitter.split(x_scaled, groups=groups))
            cv_strategy = f"GroupKFold({n_splits})"
        else:
            n_splits = min(5, max(2, len(df) // 4))
            splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            splits = list(splitter.split(x_scaled))
            cv_strategy = f"KFold({n_splits})"

        models: dict[str, lgb.LGBMRegressor] = {}
        target_metrics: list[TargetMetrics] = []
        best_params_by_target: dict[str, dict[str, Any]] = {}

        for target in TARGET_NAMES:
            y = np.clip(df[target].to_numpy(dtype=np.float64), 0.0, 100.0)

            params: dict[str, Any] = {
                "n_estimators": 160,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "min_child_samples": max(3, min(15, len(df) // 10)),
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "random_state": random_state,
                "verbosity": -1,
                "n_jobs": -1,
            }

            if use_optuna and n_trials >= 2:
                params = self._tune_target(
                    x_scaled=x_scaled,
                    y=y,
                    splits=splits,
                    n_trials=n_trials,
                    base_min_child=params["min_child_samples"],
                    random_state=random_state,
                )

            best_params_by_target[target] = params

            # Out-of-fold validation predictions
            oof_preds = np.zeros_like(y)
            for train_idx, val_idx in splits:
                fold_model = lgb.LGBMRegressor(**params)
                fold_model.fit(x_scaled[train_idx], y[train_idx])
                oof_preds[val_idx] = np.clip(fold_model.predict(x_scaled[val_idx]), 0.0, 100.0)

            mae = float(mean_absolute_error(y, oof_preds))
            rmse = float(math.sqrt(mean_squared_error(y, oof_preds)))
            r2 = float(r2_score(y, oof_preds)) if np.std(y) > 1e-6 else 0.0
            target_metrics.append(TargetMetrics(target=target, mae=mae, rmse=rmse, r2=r2))

            # Fit final model on full dataset
            final_model = lgb.LGBMRegressor(**params)
            final_model.fit(x_scaled, y)
            models[target] = final_model

        trained_at = time.time()
        model_version = f"lgbm_v1_{int(trained_at)}"
        artifact_path = self.model_dir / "bundle.joblib"
        metadata_path = self.model_dir / "metadata.json"

        report = ModelTrainingReport(
            trained_at=trained_at,
            model_version=model_version,
            sample_count=int(len(df)),
            session_count=unique_sessions,
            feature_count=len(FEATURE_NAMES),
            cv_strategy=cv_strategy,
            optuna_trials=n_trials if use_optuna else 0,
            is_demo_bootstrap=is_demo_bootstrap,
            metrics=target_metrics,
            artifact_path=str(artifact_path),
        )

        bundle = {
            "model_version": model_version,
            "feature_names": list(FEATURE_NAMES),
            "target_names": list(TARGET_NAMES),
            "scaler": scaler,
            "models": models,
            "params": best_params_by_target,
            "report": report.model_dump(),
        }
        joblib.dump(bundle, artifact_path)
        metadata_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return report

    def _tune_target(
        self,
        x_scaled: np.ndarray,
        y: np.ndarray,
        splits: list[tuple[np.ndarray, np.ndarray]],
        n_trials: int,
        base_min_child: int,
        random_state: int,
    ) -> dict[str, Any]:
        def objective(trial: optuna.Trial) -> float:
            trial_params: dict[str, Any] = {
                "n_estimators": trial.suggest_int("n_estimators", 80, 260),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "min_child_samples": trial.suggest_int("min_child_samples", max(2, base_min_child // 2), 25),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 2.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 2.0, log=True),
                "random_state": random_state,
                "verbosity": -1,
                "n_jobs": -1,
            }
            maes: list[float] = []
            for train_idx, val_idx in splits:
                m = lgb.LGBMRegressor(**trial_params)
                m.fit(x_scaled[train_idx], y[train_idx])
                preds = np.clip(m.predict(x_scaled[val_idx]), 0.0, 100.0)
                maes.append(float(mean_absolute_error(y[val_idx], preds)))
            return float(np.mean(maes))

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_state))
        study.optimize(objective, n_trials=n_trials)
        best = dict(study.best_params)
        best.update({"random_state": random_state, "verbosity": -1, "n_jobs": -1})
        return best
