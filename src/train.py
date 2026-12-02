"""Train and evaluate the X-NIDS XGBoost classifier."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.preprocess import (
    DATA_DIR,
    DEFAULT_MIN_ROWS_PER_CLASS,
    MODELS_DIR,
    ProcessedData,
    preprocess_directory,
)


def train_and_evaluate(
    data: ProcessedData,
    models_dir: Path = MODELS_DIR,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """Weight training rows by class, train XGBoost, and report test metrics."""
    sample_weights = compute_sample_weight(class_weight="balanced", y=data.y_train)

    class_count = len(np.unique(data.y_train))
    model = XGBClassifier(
        objective="binary:logistic" if class_count == 2 else "multi:softprob",
        eval_metric="logloss" if class_count == 2 else "mlogloss",
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=random_state,
        n_jobs=1,
        tree_method="hist",
    )
    model.fit(data.x_train, data.y_train, sample_weight=sample_weights)

    predictions = model.predict(data.x_test)
    precision, recall, f1_score, _ = precision_recall_fscore_support(
        data.y_test,
        predictions,
        labels=np.arange(class_count),
        zero_division=0,
    )
    matrix = confusion_matrix(data.y_test, predictions, labels=np.arange(class_count))
    metrics: dict[str, dict[str, float]] = {}
    for class_index, class_name in enumerate(data.class_names):
        true_positive = matrix[class_index, class_index]
        false_positive = matrix[:, class_index].sum() - true_positive
        false_negative = matrix[class_index, :].sum() - true_positive
        true_negative = matrix.sum() - true_positive - false_positive - false_negative
        fpr = float(false_positive / (false_positive + true_negative)) if (
            false_positive + true_negative
        ) else 0.0
        metrics[str(class_name)] = {
            "precision": float(precision[class_index]),
            "recall": float(recall[class_index]),
            "f1_score": float(f1_score[class_index]),
            "fpr": fpr,
        }

    models_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(models_dir / "xgb_nids.json")
    return metrics


def train_from_directory(
    data_dir: Path | None = None,
    models_dir: Path = MODELS_DIR,
    target_column: str | None = None,
    max_rows: int | None = None,
    min_rows_per_class: int = DEFAULT_MIN_ROWS_PER_CLASS,
) -> dict[str, dict[str, float]]:
    """Run preprocessing and model training on the CSVs in ``data_dir``."""
    processed = preprocess_directory(
        data_dir=data_dir if data_dir is not None else DATA_DIR,
        target_column=target_column,
        models_dir=models_dir,
        max_rows=max_rows,
        min_rows_per_class=min_rows_per_class,
    )
    return train_and_evaluate(processed, models_dir=models_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the X-NIDS model.")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=50_000,
        help="Maximum stratified rows to load (default: 50000; use 0 for all rows).",
    )
    parser.add_argument(
        "--min-rows-per-class",
        type=int,
        default=DEFAULT_MIN_ROWS_PER_CLASS,
        help="Reserve this many rows per class before proportional sampling (default: 250).",
    )
    arguments = parser.parse_args()
    results: dict[str, Any] = train_from_directory(
        max_rows=None if arguments.max_rows == 0 else arguments.max_rows,
        min_rows_per_class=arguments.min_rows_per_class,
    )
    for class_name, class_metrics in results.items():
        safe_name = class_name.encode("ascii", errors="backslashreplace").decode("ascii")
        print(f"{safe_name}: {class_metrics}")
