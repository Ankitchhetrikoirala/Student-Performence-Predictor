"""
ML Training & Evaluation Engine for the Intelligent Student Performance AI Agent.
Implements an 8-feature Ensemble Regressor (Ridge Linear Regression + Distance-Weighted k-NN)
in pure Python so it runs reliably with zero external compiled dependencies.
"""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "students.csv"
ARTIFACT_PATH = BASE_DIR / "model_artifact.json"

FEATURE_NAMES = [
    "previous_marks",
    "previous_cgpa",
    "attendance",
    "study_hours",
    "assignment_completion",
    "internal_marks",
    "participation",
    "learning_habit_score",
]

FEATURE_LABELS = {
    "previous_marks": "Previous Semester Marks",
    "previous_cgpa": "Previous CGPA",
    "attendance": "Attendance %",
    "study_hours": "Study Hours / Day",
    "assignment_completion": "Assignment Completion %",
    "internal_marks": "Internal Exam Marks",
    "participation": "Class Participation %",
    "learning_habit_score": "Learning Habit Score",
}

FEATURE_BOUNDS = {
    "previous_marks": (0.0, 100.0),
    "previous_cgpa": (0.0, 10.0),
    "attendance": (0.0, 100.0),
    "study_hours": (0.0, 12.0),
    "assignment_completion": (0.0, 100.0),
    "internal_marks": (0.0, 100.0),
    "participation": (0.0, 100.0),
    "learning_habit_score": (0.0, 100.0),
}


def clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, float(val)))


def generate_synthetic_dataset(n: int = 400, seed: int = 531) -> List[Dict[str, float]]:
    """Generate deterministic synthetic student records covering all 8 academic & study features."""
    rng = random.Random(seed)
    rows: List[Dict[str, float]] = []
    for _ in range(n):
        prev_marks = round(28 + rng.random() * 68, 1)
        attendance = round(45 + rng.random() * 55, 1)
        study_hours = round(rng.random() * 8.5, 1)
        assignments = round(35 + rng.random() * 65, 1)
        internal = round(clamp(prev_marks - 14 + rng.random() * 30, 0, 100), 1)
        prev_cgpa = round(clamp((prev_marks / 10.0) - 0.6 + rng.random() * 1.2, 2.5, 9.9), 2)
        participation = round(clamp(30 + attendance * 0.45 + rng.random() * 30, 0, 100), 1)
        habit = round(clamp(30 + study_hours * 5.5 + rng.random() * 35, 25, 98), 1)

        noise = (rng.random() + rng.random() + rng.random() - 1.5) * 7.5
        final_marks = clamp(
            round(
                0.20 * prev_marks
                + 0.12 * attendance
                + 0.18 * internal
                + 0.13 * assignments
                + 2.2 * study_hours
                + 1.3 * prev_cgpa
                + 0.08 * participation
                + 0.09 * habit
                + noise
                - 7.0
            ),
            0,
            100,
        )
        rows.append(
            {
                "previous_marks": prev_marks,
                "previous_cgpa": prev_cgpa,
                "attendance": attendance,
                "study_hours": study_hours,
                "assignment_completion": assignments,
                "internal_marks": internal,
                "participation": participation,
                "learning_habit_score": habit,
                "final_marks": float(final_marks),
            }
        )
    return rows


def save_dataset_csv(rows: List[Dict[str, float]], path: Path = DATA_PATH) -> None:
    fieldnames = FEATURE_NAMES + ["final_marks"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_dataset_csv(path: Path = DATA_PATH) -> List[Dict[str, float]]:
    if not path.exists():
        rows = generate_synthetic_dataset()
        save_dataset_csv(rows, path)
        return rows
    rows: List[Dict[str, float]] = []
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            parsed = {k: float(row[k]) for k in FEATURE_NAMES + ["final_marks"]}
            rows.append(parsed)
    return rows


def _solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    """Solve Ax = b using Gaussian elimination with partial pivoting."""
    n = len(b)
    aug = [a[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        denom = aug[col][col] if abs(aug[col][col]) > 1e-12 else 1e-12
        for j in range(col, n + 1):
            aug[col][j] /= denom
        for r in range(n):
            if r != col and abs(aug[r][col]) > 1e-12:
                factor = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


class HybridMLPredictor:
    """
    Hybrid Machine Learning Predictor combining:
      1. L2-Regularized Ridge Linear Regression (global trend + interpretable feature weights)
      2. Distance-Weighted k-Nearest Neighbors Regressor (local nonlinear neighborhood fit)
    """

    def __init__(self, k: int = 13, alpha: float = 2.0, ridge_weight: float = 0.55) -> None:
        self.k = k
        self.alpha = alpha
        self.ridge_weight = ridge_weight
        self.means: Dict[str, float] = {}
        self.stds: Dict[str, float] = {}
        self.weights: List[float] = []
        self.bias: float = 0.0
        self.train_x: List[List[float]] = []
        self.train_y: List[float] = []
        self.feature_importances: Dict[str, float] = {}

    def _standardize(self, row: Dict[str, float]) -> List[float]:
        return [(float(row[f]) - self.means[f]) / self.stds[f] for f in FEATURE_NAMES]

    def fit(self, rows: List[Dict[str, float]]) -> "HybridMLPredictor":
        n = len(rows)
        for f in FEATURE_NAMES:
            vals = [r[f] for r in rows]
            mean = sum(vals) / n
            var = sum((v - mean) ** 2 for v in vals) / n
            self.means[f] = mean
            self.stds[f] = math.sqrt(var) or 1.0

        self.train_x = [self._standardize(r) for r in rows]
        self.train_y = [float(r["final_marks"]) for r in rows]
        self.bias = sum(self.train_y) / n

        d = len(FEATURE_NAMES)
        xtx = [[0.0] * d for _ in range(d)]
        xty = [0.0] * d
        for vec, y in zip(self.train_x, self.train_y):
            yc = y - self.bias
            for i in range(d):
                xty[i] += vec[i] * yc
                for j in range(d):
                    xtx[i][j] += vec[i] * vec[j]
        for i in range(d):
            xtx[i][i] += self.alpha

        self.weights = _solve_linear_system(xtx, xty)
        abs_sum = sum(abs(w) for w in self.weights) or 1.0
        self.feature_importances = {
            f: round((abs(w) / abs_sum) * 100.0, 1)
            for f, w in zip(FEATURE_NAMES, self.weights)
        }
        return self

    def predict_ridge(self, features: Dict[str, float]) -> float:
        vec = self._standardize(features)
        pred = self.bias + sum(w * v for w, v in zip(self.weights, vec))
        return clamp(pred, 0.0, 100.0)

    def predict_knn(self, features: Dict[str, float]) -> float:
        vec = self._standardize(features)
        dists: List[Tuple[float, float]] = []
        for tx, ty in zip(self.train_x, self.train_y):
            dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(vec, tx)))
            dists.append((dist, ty))
        dists.sort(key=lambda item: item[0])
        top = dists[: self.k]
        num = 0.0
        den = 0.0
        for dist, y in top:
            w = 1.0 / (dist + 0.15)
            num += w * y
            den += w
        return clamp(num / (den or 1.0), 0.0, 100.0)

    def predict_one(self, features: Dict[str, float]) -> float:
        r_pred = self.predict_ridge(features)
        k_pred = self.predict_knn(features)
        blended = self.ridge_weight * r_pred + (1.0 - self.ridge_weight) * k_pred
        return round(clamp(blended, 0.0, 100.0), 1)


def evaluate_predictions(actuals: List[float], preds: List[float]) -> Dict[str, float]:
    n = len(actuals)
    mean_y = sum(actuals) / n
    mae = sum(abs(a - p) for a, p in zip(actuals, preds)) / n
    rmse = math.sqrt(sum((a - p) ** 2 for a, p in zip(actuals, preds)) / n)
    ss_res = sum((a - p) ** 2 for a, p in zip(actuals, preds))
    ss_tot = sum((a - mean_y) ** 2 for a in actuals) or 1.0
    r2 = 1.0 - (ss_res / ss_tot)
    return {"mae": round(mae, 2), "rmse": round(rmse, 2), "r2": round(r2, 3)}


def train_and_evaluate() -> Tuple[HybridMLPredictor, Dict[str, object]]:
    rows = load_dataset_csv()
    split_idx = int(len(rows) * 0.8)
    train_rows = rows[:split_idx]
    test_rows = rows[split_idx:]

    model = HybridMLPredictor(k=13, alpha=2.0, ridge_weight=0.55).fit(train_rows)

    actuals = [r["final_marks"] for r in test_rows]
    ridge_eval = evaluate_predictions(actuals, [model.predict_ridge(r) for r in test_rows])
    knn_eval = evaluate_predictions(actuals, [model.predict_knn(r) for r in test_rows])
    hybrid_eval = evaluate_predictions(actuals, [model.predict_one(r) for r in test_rows])

    metrics: Dict[str, object] = {
        "algorithm": "Hybrid Ensemble (Ridge Regression + Distance-Weighted k-NN, k=13)",
        "total_rows": len(rows),
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "mae": hybrid_eval["mae"],
        "rmse": hybrid_eval["rmse"],
        "r2": hybrid_eval["r2"],
        "benchmarks": {
            "ridge": ridge_eval,
            "weighted_knn": knn_eval,
            "hybrid_ensemble": hybrid_eval,
        },
        "feature_importances": model.feature_importances,
        "limitations": (
            "Trained on 400 synthetic student records generated with a controlled educational formula. "
            "Predictions provide actionable study guidance rather than official university grades."
        ),
    }

    ARTIFACT_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return model, metrics


if __name__ == "__main__":
    trained_model, eval_metrics = train_and_evaluate()
    print("=== Student Performance Prediction ML Training Report ===")
    print(f"Dataset rows : {eval_metrics['total_rows']} ({eval_metrics['train_rows']} train / {eval_metrics['test_rows']} test)")
    print(f"Model        : {eval_metrics['algorithm']}")
    print(f"Test MAE     : {eval_metrics['mae']} marks")
    print(f"Test RMSE    : {eval_metrics['rmse']} marks")
    print(f"Test R^2     : {eval_metrics['r2']}")
    print("\nStandardized Feature Importances (%):")
    for fname, imp in sorted(eval_metrics["feature_importances"].items(), key=lambda kv: kv[1], reverse=True):
        print(f"  - {FEATURE_LABELS[fname]:28s}: {imp}%")
