from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = Path(__file__).resolve().parent / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUT_MODEL_PATH = ROOT / "model" / "churn_model.json"


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / (len(pos) * len(neg))


def train_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lr: float = 0.1,
    l2: float = 1e-3,
    epochs: int = 2500,
) -> tuple[np.ndarray, float]:
    n_samples, _ = X_train.shape
    w = np.zeros(X_train.shape[1], dtype=np.float64)
    b = 0.0

    for _ in range(epochs):
        logits = X_train @ w + b
        probs = sigmoid(logits)
        error = probs - y_train
        grad_w = (X_train.T @ error) / n_samples + l2 * w
        grad_b = float(np.mean(error))
        w -= lr * grad_w
        b -= lr * grad_b

    return w, b


def evaluate(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    tp = float(np.sum((preds == 1) & (y_true == 1)))
    tn = float(np.sum((preds == 0) & (y_true == 0)))
    fp = float(np.sum((preds == 1) & (y_true == 0)))
    fn = float(np.sum((preds == 0) & (y_true == 1)))

    accuracy = (tp + tn) / max(len(y_true), 1)
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-12)
    auc = compute_roc_auc(y_true, probs)

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
    }


def load_telco_rows(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    x_rows: list[list[float]] = []
    y_rows: list[int] = []

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_tenure = (row.get("tenure") or "").strip()
            raw_charges = (row.get("MonthlyCharges") or "").strip()
            raw_churn = (row.get("Churn") or "").strip()

            if raw_churn not in ("Yes", "No", "1", "0"):
                continue

            try:
                tenure = float(raw_tenure)
                charges = float(raw_charges)
            except ValueError:
                continue

            if not (0.0 <= tenure <= 120.0 and 0.0 <= charges <= 500.0):
                continue

            target = 1 if raw_churn in ("Yes", "1") else 0
            x_rows.append([tenure, charges])
            y_rows.append(target)

    if not x_rows:
        raise RuntimeError("No valid rows remained after filtering Telco dataset.")

    return np.asarray(x_rows, dtype=np.float64), np.asarray(y_rows, dtype=np.int64)


def main() -> None:
    X, y = load_telco_rows(CSV_PATH)

    rng = np.random.default_rng(42)
    indices = rng.permutation(len(X))
    split_idx = int(0.8 * len(X))
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]

    X_train_raw, y_train = X[train_idx], y[train_idx]
    X_test_raw, y_test = X[test_idx], y[test_idx]

    mean = np.mean(X_train_raw, axis=0)
    scale = np.std(X_train_raw, axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)

    X_train = (X_train_raw - mean) / scale
    X_test = (X_test_raw - mean) / scale

    coef, intercept = train_logreg(X_train, y_train, lr=0.1, l2=1e-3, epochs=2500)
    test_probs = sigmoid(X_test @ coef + intercept)
    threshold = 0.5
    metrics = evaluate(y_test, test_probs, threshold=threshold)

    payload = {
        "model_name": "churn-predictor",
        "model_version": "1.0.0",
        "features": ["tenure_months", "monthly_charges_usd"],
        "scaler_mean": [round(float(v), 8) for v in mean],
        "scaler_scale": [round(float(v), 8) for v in scale],
        "coef": [round(float(v), 8) for v in coef],
        "intercept": round(float(intercept), 8),
        "threshold": threshold,
        "training_source": "WA_Fn-UseC_-Telco-Customer-Churn.csv",
        "test_metrics": metrics,
    }

    OUT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_MODEL_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("Exported:", OUT_MODEL_PATH)
    print("Threshold:", threshold)
    print("Test metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()