import hashlib
import json
from pathlib import Path

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def _fit_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    steps: int = 2000,
    l2: float = 1e-4,
) -> tuple[np.ndarray, float]:
    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0

    for _ in range(steps):
        logits = X @ w + b
        preds = _sigmoid(logits)
        err = preds - y
        grad_w = (X.T @ err) / n_samples + l2 * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b

    return w, b


def _roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / (len(pos) * len(neg))


def main() -> None:
    rng = np.random.default_rng(42)
    n = 1500
    tenure = rng.integers(0, 121, size=n).astype(np.float64)
    charges = np.round(rng.uniform(0.0, 500.0, size=n), 2).astype(np.float64)
    X = np.column_stack([tenure, charges])

    logits = -1.2 - 0.025 * X[:, 0] + 0.011 * X[:, 1]
    probs = _sigmoid(logits)
    y = (rng.random(n) < probs).astype(np.float64)

    perm = rng.permutation(n)
    split = int(0.8 * n)
    train_idx, test_idx = perm[:split], perm[split:]
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    mean = np.mean(X_train, axis=0)
    scale = np.std(X_train, axis=0)
    scale = np.where(scale == 0.0, 1.0, scale)

    X_train_scaled = (X_train - mean) / scale
    X_test_scaled = (X_test - mean) / scale

    coef, intercept = _fit_logistic_regression(X_train_scaled, y_train)

    test_probs = _sigmoid(X_test_scaled @ coef + intercept)
    test_preds = (test_probs >= 0.5).astype(int)
    acc = round(float(np.mean(test_preds == y_test.astype(int))), 4)
    auc = round(float(_roc_auc_score(y_test.astype(int), test_probs)), 4)

    out_dir = Path("model")
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "churn_model.json"

    weights_payload = {
        "model_type": "standard_scaler_logistic_regression",
        "features": ["tenure_months", "monthly_charges_usd"],
        "scaler_mean": [float(v) for v in mean],
        "scaler_scale": [float(v) for v in scale],
        "coef": [float(v) for v in coef],
        "intercept": float(intercept),
        "threshold": 0.5,
    }
    weights_path.write_text(json.dumps(weights_payload, indent=2), encoding="utf-8")
    sha256 = hashlib.sha256(weights_path.read_bytes()).hexdigest()

    model_cfg = {
        "model_name": "churn-predictor",
        "model_version": "1.0.0",
        "artifact_path": "model/churn_model.json",
        "sha256": sha256,
        "features": ["tenure_months", "monthly_charges_usd"],
        "bounds": {
            "tenure_months": {"min": 0.0, "max": 120.0},
            "monthly_charges_usd": {"min": 0.0, "max": 500.0},
        },
        "metrics": {"test_accuracy": acc, "test_roc_auc": auc},
        "max_batch_size": 100,
        "max_body_bytes": 65536,
    }
    Path("model.json").write_text(json.dumps(model_cfg, indent=2), encoding="utf-8")

    print(f"Saved {weights_path} (SHA-256: {sha256[:12]}...)")
    print(f"Test Accuracy: {acc} | Test ROC-AUC: {auc}")
    print("Updated model.json")


if __name__ == "__main__":
    main()
