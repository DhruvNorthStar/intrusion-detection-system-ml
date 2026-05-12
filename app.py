from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.predict import load_artifacts, predict, preprocess_input


st.set_page_config(
    page_title="IDS - Intrusion Detection System",
    page_icon="🛡️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

st.sidebar.title("IDS - Intrusion Detection System")
st.sidebar.markdown("### BCA Mini Project")
st.sidebar.markdown("Team: Cyber Defenders")
st.sidebar.markdown("Guide: Department of Computer Applications")

model_choice = st.sidebar.selectbox(
    "Select model for prediction",
    ["Decision Tree", "Random Forest", "Logistic Regression"],
)

st.title("Machine Learning Based Intrusion Detection System")

try:
    with st.spinner("Loading models and preprocessing artifacts..."):
        models, encoders, scaler = load_artifacts()
except Exception as exc:
    st.error(
        "Could not load model artifacts. Run training first: python src/train.py\n"
        f"Details: {exc}"
    )
    st.stop()

tab_eval, tab_predict = st.tabs(["📊 Model Evaluation", "🔍 Live Prediction"])

with tab_eval:
    st.subheader("Model Performance Overview")

    comparison_csv = MODELS_DIR / "comparison.csv"
    accuracy_chart = MODELS_DIR / "accuracy_comparison.png"
    fi_chart = MODELS_DIR / "feature_importance.png"

    if accuracy_chart.exists():
        st.image(str(accuracy_chart), caption="Accuracy Comparison", use_container_width=True)
    else:
        st.warning("accuracy_comparison.png not found. Run: python src/evaluate.py")

    if comparison_csv.exists():
        comp_df = pd.read_csv(comparison_csv)
        st.dataframe(
            comp_df.style.format({"Accuracy": "{:.4f}"}),
            use_container_width=True,
            height=200,
        )

        if model_choice in comp_df["Model"].values:
            metric_acc = float(
                comp_df.loc[comp_df["Model"] == model_choice, "Accuracy"].iloc[0]
            )
            st.metric(label=f"{model_choice} Accuracy", value=f"{metric_acc:.2%}")
    else:
        st.warning("comparison.csv not found. Run: python src/evaluate.py")

    selected_cm = st.selectbox(
        "Choose confusion matrix",
        ["Decision Tree", "Random Forest", "Logistic Regression"],
        key="cm_select",
    )
    cm_file = MODELS_DIR / f"{selected_cm.replace(' ', '_').lower()}_confusion_matrix.png"

    if cm_file.exists():
        st.image(str(cm_file), caption=f"{selected_cm} Confusion Matrix", use_container_width=True)
    else:
        st.warning(f"{cm_file.name} not found. Run: python src/evaluate.py")

    if fi_chart.exists():
        st.image(str(fi_chart), caption="Top 15 Feature Importances (Random Forest)")
    else:
        st.warning("feature_importance.png not found. Run: python src/evaluate.py")

with tab_predict:
    st.subheader("Upload Network Traffic CSV for Live Prediction")

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file)
            st.write("Preview of uploaded data")
            st.dataframe(raw_df.head(), use_container_width=True)

            with st.spinner("Preprocessing input and generating predictions..."):
                selected_model = models[model_choice]
                X_scaled = preprocess_input(raw_df, encoders, scaler)
                result_df = predict(selected_model, X_scaled)

            st.success("Prediction completed successfully.")
            st.dataframe(result_df, use_container_width=True)

            total_records = len(result_df)
            attack_records = int((result_df["Predicted_Label"] != "Normal").sum())
            normal_records = total_records - attack_records

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Records", f"{total_records}")
            c2.metric("Attack Records", f"{attack_records}")
            normal_pct = (normal_records / total_records * 100.0) if total_records else 0.0
            c3.metric("Normal Traffic", f"{normal_pct:.2f}%")

            label_counts = result_df["Predicted_Label"].value_counts().reset_index()
            label_counts.columns = ["Label", "Count"]
            pie_fig = px.pie(
                label_counts,
                names="Label",
                values="Count",
                title="Distribution of Predicted Labels",
                hole=0.35,
            )
            st.plotly_chart(pie_fig, use_container_width=True)

            if attack_records > 0:
                st.warning("Potential intrusions detected. Review attack-labelled records.")
            else:
                st.success("No attacks detected in uploaded data.")

        except ValueError as ve:
            st.error(
                "Input preprocessing failed. Verify CSV has NSL-KDD columns.\n"
                f"Details: {ve}"
            )
        except Exception as exc:
            st.error(f"Unexpected error during prediction: {exc}")
