from __future__ import annotations

from pathlib import Path
from typing import Dict

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

try:
    from .preprocess import full_pipeline
except ImportError:
    from preprocess import full_pipeline


def train_decision_tree(X_train, y_train) -> DecisionTreeClassifier:
    model = DecisionTreeClassifier(max_depth=20, random_state=42)
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def train_logistic_regression(X_train, y_train) -> LogisticRegression:
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


def train_all_models(X_train, y_train) -> Dict[str, object]:
    dt_model = train_decision_tree(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)
    lr_model = train_logistic_regression(X_train, y_train)

    return {
        "Decision Tree": dt_model,
        "Random Forest": rf_model,
        "Logistic Regression": lr_model,
    }


def save_model(model, path: str) -> None:
    joblib.dump(model, path)


def load_model(path: str):
    return joblib.load(path)


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parents[1]
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    train_path = data_dir / "KDDTrain+.csv"
    test_path = data_dir / "KDDTest+.csv"

    X_train, X_test, y_train, y_test, encoders, scaler = full_pipeline(
        str(train_path), str(test_path)
    )

    models = train_all_models(X_train, y_train)

    for model_name, model in models.items():
        train_preds = model.predict(X_train)
        train_acc = accuracy_score(y_train, train_preds)
        print(f"{model_name} Training Accuracy: {train_acc:.4f}")

    save_model(models["Decision Tree"], str(models_dir / "decision_tree_model.joblib"))
    save_model(models["Random Forest"], str(models_dir / "random_forest_model.joblib"))
    save_model(
        models["Logistic Regression"],
        str(models_dir / "logistic_regression_model.joblib"),
    )

    joblib.dump(encoders, str(models_dir / "encoders.joblib"))
    joblib.dump(scaler, str(models_dir / "scaler.joblib"))

    test_acc_rf = accuracy_score(y_test, models["Random Forest"].predict(X_test))
    print(f"Random Forest Test Accuracy: {test_acc_rf:.4f}")
    print(f"Saved models and preprocessing artifacts in: {models_dir}")
