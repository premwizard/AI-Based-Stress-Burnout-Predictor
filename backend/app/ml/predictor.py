"""Real-time Pure ML inference and SHAP behavioral explainability."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import shap
from pydantic import BaseModel, ConfigDict

from app.ml.dataset import FEATURE_NAMES, TARGET_NAMES
from app.schemas import BehavioralFeatureWindow

logger = logging.getLogger(__name__)


class FeatureAttribution(BaseModel):
    """SHAP contribution of one behavioral feature toward a target prediction."""

    model_config = ConfigDict(extra="forbid")

    target: str
    feature: str
    raw_value: float
    shap_impact: float


class PredictionResult(BaseModel):
    """Real-time Pure ML prediction with SHAP explainability."""

    model_config = ConfigDict(extra="forbid")

    timestamp: float
    model_version: str
    stress_level: float
    burnout_risk: float
    mental_fatigue: float
    productivity_score: float
    top_drivers: list[FeatureAttribution]


class StressBurnoutPredictor:
    """Thread-safe LightGBM predictor with SHAP TreeExplainer attributions."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self.bundle_path = self.model_dir / "bundle.joblib"
        self.metadata_path = self.model_dir / "metadata.json"
        self._lock = threading.RLock()
        self._bundle: dict[str, Any] | None = None
        self._explainers: dict[str, shap.TreeExplainer] = {}
        self.reload()

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._bundle is not None

    @property
    def model_version(self) -> str | None:
        with self._lock:
            return self._bundle.get("model_version") if self._bundle else None

    def get_report(self) -> dict[str, Any] | None:
        with self._lock:
            if self._bundle and "report" in self._bundle:
                return dict(self._bundle["report"])
            return None

    def reload(self) -> bool:
        """Load or reload the serialized model bundle from disk."""
        with self._lock:
            if not self.bundle_path.exists():
                self._bundle = None
                self._explainers = {}
                return False
            try:
                bundle = joblib.load(self.bundle_path)
                explainers = {
                    target: shap.TreeExplainer(model)
                    for target, model in bundle["models"].items()
                }
                self._bundle = bundle
                self._explainers = explainers
                return True
            except Exception as exc:
                logger.error("Failed to load model bundle from %s: %s", self.bundle_path, exc)
                self._bundle = None
                self._explainers = {}
                return False

    def predict(self, window: BehavioralFeatureWindow, top_k: int = 5) -> PredictionResult | None:
        """Predict all 4 targets and compute top SHAP feature drivers for one window."""
        with self._lock:
            if self._bundle is None:
                return None

            feature_names: list[str] = self._bundle["feature_names"]
            scaler = self._bundle["scaler"]
            models = self._bundle["models"]

            raw_vec = np.asarray(
                [[float(getattr(window, col)) for col in feature_names]],
                dtype=np.float64,
            )
            scaled_vec = scaler.transform(raw_vec)

            scores: dict[str, float] = {}
            for target in TARGET_NAMES:
                pred = float(models[target].predict(scaled_vec)[0])
                scores[target] = float(np.clip(pred, 0.0, 100.0))

            # Compute SHAP drivers primarily for stress_level and mental_fatigue
            drivers: list[FeatureAttribution] = []
            for target in ("stress_level", "mental_fatigue"):
                explainer = self._explainers.get(target)
                if explainer is None:
                    continue
                shap_vals = np.asarray(explainer.shap_values(scaled_vec), dtype=np.float64).reshape(-1)
                top_indices = np.argsort(np.abs(shap_vals))[::-1][:top_k]
                for idx in top_indices:
                    fname = feature_names[int(idx)]
                    drivers.append(
                        FeatureAttribution(
                            target=target,
                            feature=fname,
                            raw_value=float(raw_vec[0, int(idx)]),
                            shap_impact=float(shap_vals[int(idx)]),
                        )
                    )

            drivers.sort(key=lambda d: abs(d.shap_impact), reverse=True)
            return PredictionResult(
                timestamp=time.time(),
                model_version=str(self._bundle["model_version"]),
                stress_level=scores["stress_level"],
                burnout_risk=scores["burnout_risk"],
                mental_fatigue=scores["mental_fatigue"],
                productivity_score=scores["productivity_score"],
                top_drivers=drivers[:top_k],
            )
