from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd

try:
    from .preprocess import get_column_names
except ImportError:
    from preprocess import get_column_names


def _safe_label_encode(series: pd.Series, classes: np.ndarray) -> pd.Series:
    class_to_int = {label: idx for idx, label in enumerate(classes)}
    encoded = series.map(class_to_int)
    return encoded.fillna(-1).astype(int)


def preprocess_input(df: pd.DataFrame, encoders: Dict[str, object], scaler) -> np.ndarray:
    """Prepare raw NSL-KDD-like dataframe for model inference."""
    processed_df = df.copy()

    base_cols = get_column_names()
    feature_cols = [col for col in base_cols if col not in {"label", "difficulty"}]

    if "difficulty" in processed_df.columns:
        processed_df = processed_df.drop(columns=["difficulty"])

    if "label" in processed_df.columns:
        processed_df = processed_df.drop(columns=["label"])

    missing_cols = [col for col in feature_cols if col not in processed_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    processed_df = processed_df[feature_cols]

    for col in ["protocol_type", "service", "flag"]:
        if col not in encoders:
            raise ValueError(f"Encoder for column '{col}' not found.")
        processed_df[col] = _safe_label_encode(processed_df[col], encoders[col].classes_)

    scaled = scaler.transform(processed_df)
    return scaled


def predict(model, X_scaled, label_classes=None) -> pd.DataFrame:
    """Run model prediction and return labels with confidence."""
    preds = model.predict(X_scaled)

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_scaled)
        confidence = np.max(proba, axis=1)
    else:
        confidence = np.ones(len(preds), dtype=float)

    result_df = pd.DataFrame(
        {
            "Predicted_Label": preds,
            "Confidence": np.round(confidence, 4),
        }
    )
    return result_df


def load_artifacts() -> Tuple[Dict[str, object], object, Dict[str, object]]:
    """Load trained models, encoders, and scaler from models folder."""
    base_dir = Path(__file__).resolve().parents[1]
    models_dir = base_dir / "models"

    models = {
        "Decision Tree": joblib.load(models_dir / "decision_tree_model.joblib"),
        "Random Forest": joblib.load(models_dir / "random_forest_model.joblib"),
        "Logistic Regression": joblib.load(models_dir / "logistic_regression_model.joblib"),
    }
    encoders = joblib.load(models_dir / "encoders.joblib")
    scaler = joblib.load(models_dir / "scaler.joblib")

    return models, encoders, scaler
