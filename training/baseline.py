from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

CSV_PATH = Path(__file__).resolve().parent / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_telco_targets(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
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


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = float(np.sum((y_pred == 1) & (y_true == 1)))
    tn = float(np.sum((y_pred == 0) & (y_true == 0)))
    fp = float(np.sum((y_pred == 1) & (y_true == 0)))
    fn = float(np.sum((y_pred == 0) & (y_true == 1)))

    accuracy = (tp + tn) / max(len(y_true), 1)
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = (2.0 * precision * recall) / max(precision + recall, 1e-12)

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def main() -> None:
    X, y = load_telco_targets(CSV_PATH)

    rng = np.random.default_rng(42)
    indices = rng.permutation(len(X))
    split_idx = int(0.8 * len(X))
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]

    y_train = y[train_idx]
    y_test = y[test_idx]

    majority_class = 1 if float(np.mean(y_train)) >= 0.5 else 0
    constant_prob = float(np.mean(y_train))
    y_pred = np.full(len(y_test), majority_class, dtype=np.int64)
    metrics = compute_metrics(y_test, y_pred)

    report = {
        "baseline_type": "majority_class",
        "majority_class": majority_class,
        "train_positive_rate": round(constant_prob, 4),
        "test_positive_rate": round(float(np.mean(y_test)), 4),
        "test_metrics": metrics,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
