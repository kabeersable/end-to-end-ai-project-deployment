from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


class ModelNotReadyError(RuntimeError):
    pass


class ModelInputError(ValueError):
    pass


class JsonLinearChurnModel:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.mean = np.asarray(payload["scaler_mean"], dtype=np.float64)
        self.scale = np.asarray(payload["scaler_scale"], dtype=np.float64)
        self.coef = np.asarray(payload["coef"], dtype=np.float64)
        self.intercept = float(payload["intercept"])
        self.threshold = float(payload.get("threshold", 0.5))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scaled = (X - self.mean) / self.scale
        logits = scaled @ self.coef + self.intercept
        clipped = np.clip(logits, -500.0, 500.0)
        p1 = 1.0 / (1.0 + np.exp(-clipped))
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= self.threshold).astype(int)


class InferenceEngine:
    def __init__(self, config_path: Path | None = None) -> None:
        base_dir = Path(__file__).resolve().parent
        self.config_path = Path(config_path) if config_path else (base_dir / "model.json")
        self.model: Any = None
        self.model_name: str = "unknown"
        self.model_version: str = "unknown"
        self.features: list[str] = []
        self.bounds: dict[str, dict[str, float]] = {}
        self.max_batch_size: int = 100
        self.max_body_bytes: int = 65536
        self.ready: bool = False
        self.load_error: str | None = None

    def load(self) -> None:
        self.ready = False
        self.load_error = None
        try:
            cfg = json.loads(self.config_path.read_text(encoding="utf-8-sig"))
            self.model_name = str(cfg.get("model_name", "retention-classifier"))
            self.model_version = str(cfg.get("model_version", "1.0.0"))
            self.features = list(cfg.get("features", ["tenure_months", "monthly_charges_usd"]))
            self.bounds = dict(cfg.get("bounds", {}))
            self.max_batch_size = int(cfg.get("max_batch_size", 100))
            self.max_body_bytes = int(cfg.get("max_body_bytes", 65536))

            artifact_raw = cfg.get("artifact_path")
            if not artifact_raw:
                raise ModelNotReadyError("artifact_path is missing in model.json")

            artifact_path = Path(artifact_raw)
            if not artifact_path.is_absolute() and not artifact_path.exists():
                candidate = self.config_path.parent / artifact_path
                if candidate.exists():
                    artifact_path = candidate

            if not artifact_path.exists():
                raise ModelNotReadyError(f"Artifact missing: {artifact_path}")

            payload = json.loads(artifact_path.read_text(encoding="utf-8-sig"))
            loaded: Any = JsonLinearChurnModel(payload)

            if not hasattr(loaded, "predict"):
                raise ModelNotReadyError("Loaded artifact lacks predict()")

            self.model = loaded
            self.ready = True
        except Exception as exc:
            self.model = None
            self.ready = False
            self.load_error = str(exc)
            raise ModelNotReadyError(self.load_error) from exc

    def _validate_record(self, record: dict[str, Any]) -> list[float]:
        expected = set(self.features)
        provided = set(record.keys())

        missing = sorted(expected - provided)
        if missing:
            raise ModelInputError(f"Missing features: {missing}")

        extra = sorted(provided - expected)
        if extra:
            raise ModelInputError(f"Extra features: {extra}")

        row: list[float] = []
        for feat in self.features:
            val = record[feat]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ModelInputError(f"Feature '{feat}' must be numeric")
            fval = float(val)
            if not math.isfinite(fval):
                raise ModelInputError(f"Feature '{feat}' must be finite")

            feat_bounds = self.bounds.get(feat, {})
            if "min" in feat_bounds and fval < float(feat_bounds["min"]):
                raise ModelInputError(f"Feature '{feat}' below minimum {feat_bounds['min']}")
            if "max" in feat_bounds and fval > float(feat_bounds["max"]):
                raise ModelInputError(f"Feature '{feat}' above maximum {feat_bounds['max']}")

            row.append(fval)
        return row

    def predict_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.ready or self.model is None:
            raise ModelNotReadyError("Model is not loaded")
        if not records:
            raise ModelInputError("Records list cannot be empty")
        if len(records) > self.max_batch_size:
            raise ModelInputError(f"Batch size exceeds limit of {self.max_batch_size}")

        matrix = np.asarray([self._validate_record(r) for r in records], dtype=np.float64)
        preds = self.model.predict(matrix)
        probs = self.model.predict_proba(matrix) if hasattr(self.model, "predict_proba") else None

        outputs: list[dict[str, Any]] = []
        for i, p in enumerate(preds):
            item: dict[str, Any] = {
                "prediction": int(p) if isinstance(p, (np.integer, int)) else p,
                "model_version": self.model_version,
            }
            if probs is not None:
                item["churn_probability"] = float(probs[i][-1])
            outputs.append(item)
        return outputs
