from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

try:
    from .preprocess import (
        encode_categoricals,
        get_X_y,
        load_data,
        map_labels,
        scale_features,
    )
    from .train import load_model
except ImportError:
    from preprocess import encode_categoricals, get_X_y, load_data, map_labels, scale_features
    from train import load_model


BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"


def evaluate_model(model, X_test, y_test, model_name: str) -> Dict[str, object]:
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, output_dict=True)

    print(f"\n{model_name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    cm_path = MODELS_DIR / f"{model_name.replace(' ', '_').lower()}_confusion_matrix.png"
    plt.savefig(cm_path, dpi=200)
    plt.close()

    return {
        "model_name": model_name,
        "accuracy": acc,
        "classification_report": report_dict,
    }


def compare_models(models_dict: Dict[str, object], X_test, y_test) -> pd.DataFrame:
    results: List[Dict[str, object]] = []

    for model_name, model in models_dict.items():
        eval_result = evaluate_model(model, X_test, y_test, model_name)
        results.append(
            {
                "Model": eval_result["model_name"],
                "Accuracy": eval_result["accuracy"],
            }
        )

    comparison_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)
    comparison_path = MODELS_DIR / "comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    plt.figure(figsize=(8, 5))
    ax = sns.barplot(data=comparison_df, x="Model", y="Accuracy", palette="viridis")
    ax.set_title("Model Accuracy Comparison")
    ax.set_ylim(0, 1)
    for idx, row in comparison_df.reset_index(drop=True).iterrows():
        ax.text(idx, row["Accuracy"] + 0.01, f"{row['Accuracy']:.3f}", ha="center")
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "accuracy_comparison.png", dpi=200)
    plt.close()

    return comparison_df


def get_feature_importance(rf_model, feature_names) -> pd.DataFrame:
    importances = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": rf_model.feature_importances_,
        }
    ).sort_values(by="Importance", ascending=False)

    top_features = importances.head(15).sort_values(by="Importance", ascending=True)

    plt.figure(figsize=(10, 7))
    sns.barplot(data=top_features, x="Importance", y="Feature", palette="mako")
    plt.title("Top 15 Random Forest Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "feature_importance.png", dpi=200)
    plt.close()

    return importances


if __name__ == "__main__":
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_path = DATA_DIR / "KDDTrain+.csv"
    test_path = DATA_DIR / "KDDTest+.csv"

    train_df, test_df = load_data(str(train_path), str(test_path))
    train_df = map_labels(train_df)
    test_df = map_labels(test_df)
    train_df, test_df, _ = encode_categoricals(train_df, test_df)

    X_train_df, y_train = get_X_y(train_df)
    X_test_df, y_test = get_X_y(test_df)

    _, X_test_scaled, _ = scale_features(X_train_df, X_test_df)

    models = {
        "Decision Tree": load_model(str(MODELS_DIR / "decision_tree_model.joblib")),
        "Random Forest": load_model(str(MODELS_DIR / "random_forest_model.joblib")),
        "Logistic Regression": load_model(str(MODELS_DIR / "logistic_regression_model.joblib")),
    }

    comparison = compare_models(models, X_test_scaled, y_test)
    _ = get_feature_importance(models["Random Forest"], X_train_df.columns.tolist())

    print("\nModel Comparison Table:")
    print(comparison.to_string(index=False))
