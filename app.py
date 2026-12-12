"""Streamlit entry point and persistent application sidebar."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from src.model_engine import ModelBundle, train_and_compare
from src.preprocessor import PreparedData, prepare_dataset


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "Chronic_Kidney_Disease.csv"
CRITERION_MODES = (
    "Auto-Select Best (Gini vs. Entropy)",
    "Force Gini",
    "Force Entropy",
)
MISSING_MODES = ("Native NaN Split", "Median/Mode Imputation")


@st.cache_resource(show_spinner="Cleaning data and benchmarking Random Forests…")
def build_artifacts(
    csv_bytes: bytes,
    missing_strategy: str,
    criterion_mode: str,
    n_estimators: int,
    max_depth: int,
) -> tuple[PreparedData, ModelBundle]:
    frame = pd.read_csv(BytesIO(csv_bytes))
    prepared = prepare_dataset(frame, missing_strategy=missing_strategy)
    bundle = train_and_compare(
        prepared,
        criterion_mode=criterion_mode,
        n_estimators=n_estimators,
        max_depth=max_depth,
    )
    return prepared, bundle


st.set_page_config(
    page_title="CKD Progression Modeling",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.title("Chronic Kidney Disease Modeling")
st.caption("Random Forest classification with transparent preprocessing and SHAP explanations.")

with st.sidebar:
    st.header("Model controls")
    uploaded_file = st.file_uploader("Test another CSV dataset", type=["csv"])
    if uploaded_file is None:
        if not DEFAULT_DATASET.exists():
            st.error(f"Default dataset not found: {DEFAULT_DATASET.name}")
            st.stop()
        csv_bytes = DEFAULT_DATASET.read_bytes()
        st.caption(f"Dataset: `{DEFAULT_DATASET.name}`")
    else:
        csv_bytes = uploaded_file.getvalue()
        st.caption(f"Dataset: `{uploaded_file.name}`")

    criterion_mode = st.radio("Criterion mode", CRITERION_MODES, index=0)
    n_estimators = st.slider("Number of trees", 10, 300, 100, step=10)
    max_depth = st.slider("Maximum tree depth", 2, 20, 6)
    missing_strategy = st.selectbox("Missing-value handling", MISSING_MODES, index=0)

    try:
        prepared, bundle = build_artifacts(
            csv_bytes,
            missing_strategy,
            criterion_mode,
            n_estimators,
            max_depth,
        )
    except (ValueError, RuntimeError, OSError, pd.errors.ParserError) as error:
        st.error(f"Could not prepare or train the model: {error}")
        st.stop()

    st.divider()
    st.subheader(f"Active model: {bundle.selected_criterion}")
    selected_metrics = bundle.comparison.loc[bundle.selected_criterion]
    st.metric("CV Macro F1", f"{selected_metrics['Macro F1']:.3f}")
    st.metric("CV Accuracy", f"{selected_metrics['Accuracy']:.3f}")
    st.caption(f"{bundle.cv_splits}-fold stratified cross-validation")

st.session_state["prepared_data"] = prepared
st.session_state["model_bundle"] = bundle
st.session_state["source_name"] = uploaded_file.name if uploaded_file else DEFAULT_DATASET.name

pages = [
    st.Page(
        "pages/1_biomarker_insights.py",
        title="Progression & Biomarker Insights",
        icon="📊",
        default=True,
    ),
    st.Page(
        "pages/2_patient_screener.py",
        title="Patient Progression Screener",
        icon="🧪",
    ),
]
navigation = st.navigation(pages)
navigation.run()
