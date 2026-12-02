"""Make X-NIDS predictions and explain them with TreeSHAP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from src.preprocess import MODELS_DIR


def _class_shap_values(
    values: Any,
    class_index: int,
    feature_count: int,
    class_count: int,
) -> np.ndarray:
    """Normalize SHAP's binary and multiclass return shapes for one sample."""
    if isinstance(values, list):
        selected = np.asarray(values[class_index])
        return selected.reshape(-1, feature_count)[0]

    array = np.asarray(values)
    if array.ndim == 1 and array.size == feature_count:
        return array if class_count != 2 or class_index == 1 else -array
    if array.ndim == 2 and array.shape[-1] == feature_count:
        selected = array[0]
        return selected if class_count != 2 or class_index == 1 else -selected
    if array.ndim == 3:
        if array.shape[0] == 1 and array.shape[1] == feature_count:
            if array.shape[2] > 1:
                return array[0, :, class_index]
            selected = array[0, :, 0]
            return selected if class_count != 2 or class_index == 1 else -selected
        if array.shape[1] == 1 and array.shape[2] == feature_count:
            return array[class_index, 0, :]
    raise ValueError(f"Unexpected SHAP output shape: {array.shape}")


def predict_with_explanation(
    flow_features: dict[str, float],
    threshold: float = 0.75,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Predict an attack label and return its confidence and top SHAP features."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    scaler = joblib.load(models_dir / "scaler.joblib")
    label_encoder = joblib.load(models_dir / "label_encoder.joblib")
    feature_names: list[str] = json.loads(
        (models_dir / "feature_names.json").read_text(encoding="utf-8")
    )
    missing_features = set(feature_names) - flow_features.keys()
    if missing_features:
        raise ValueError(f"Missing flow features: {', '.join(sorted(missing_features))}")

    row = pd.DataFrame([[flow_features[name] for name in feature_names]], columns=feature_names)
    numeric_values = row.to_numpy(dtype=float)
    if not np.isfinite(numeric_values).all():
        raise ValueError("Flow features must be finite numeric values")
    scaled_row = scaler.transform(row)

    model = XGBClassifier()
    model.load_model(models_dir / "xgb_nids.json")
    probabilities = model.predict_proba(scaled_row)[0]
    predicted_class = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_class])
    prediction = (
        "Needs_Review"
        if confidence < threshold
        else str(label_encoder.inverse_transform([predicted_class])[0])
    )

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(scaled_row)
    contributions = _class_shap_values(
        shap_values,
        predicted_class,
        len(feature_names),
        len(label_encoder.classes_),
    )
    top_indexes = np.argsort(np.abs(contributions))[::-1][:3]
    top_features = [
        {"feature": feature_names[index], "shap_value": float(contributions[index])}
        for index in top_indexes
    ]
    return {
        "prediction": prediction,
        "confidence": confidence,
        "needs_review": prediction == "Needs_Review",
        "top_features": top_features,
    }
