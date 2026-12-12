"""Interactive single-patient prediction and local SHAP explanation."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import shap

from src.model_engine import aggregate_shap_by_feature, class_explanation


data = st.session_state["prepared_data"]
bundle = st.session_state["model_bundle"]

st.title("Patient Progression Screener")
st.caption(
    "An exploratory prediction for this dataset's recorded outcome. This is not a diagnosis "
    "and does not replace clinical assessment."
)
if len(data.class_names) == 2 and any(
    "stage not recorded" in name.lower() for name in data.class_names
):
    st.info("The supplied dataset has no CKD stage labels; predictions are CKD / no-CKD classes only.")

def _default_value(column: str):
    series = data.X_train[column]
    if column in data.numeric_features:
        numeric = pd.to_numeric(series, errors="coerce")
        return float(numeric.median()) if numeric.notna().any() else 0.0
    modes = series.dropna().mode()
    return str(modes.iloc[0]) if not modes.empty else "unknown"


def _input_label(column: str) -> str:
    label = column.replace("_", " ").title()
    units = {
        "age": "years",
        "bp": "mmHg",
        "bgr": "mg/dL",
        "bu": "mg/dL",
        "sc": "mg/dL",
        "sod": "mEq/L",
        "pot": "mEq/L",
        "hemo": "g/dL",
        "pcv": "%",
        "wbcc": "cells/cumm",
        "rbcc": "million/cumm",
    }
    if column in units:
        label += f" ({units[column]})"
    return label


numeric_groups = {
    "Blood Panel": ["age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc"],
    "Urine Panel": ["sg", "al", "su", "rbc", "pc", "pcc", "ba"],
    "Comorbidities": ["htn", "dm", "cad", "appet", "pe", "ane"],
}
available_features = list(data.X_train.columns)
assigned = {column for columns in numeric_groups.values() for column in columns}
for feature in available_features:
    if feature not in assigned:
        numeric_groups["Comorbidities"].append(feature)

submitted_values: dict[str, object] | None = None
with st.form("patient_screener"):
    st.markdown("Defaults use the training-set median for numeric inputs and mode for categories.")
    columns = st.columns(3)
    for column_container, (group_name, group_features) in zip(columns, numeric_groups.items()):
        with column_container:
            st.subheader(group_name)
            for feature in group_features:
                if feature not in available_features:
                    continue
                default = _default_value(feature)
                input_area, missing_area = st.columns([4, 1])
                with input_area:
                    if feature in data.numeric_features:
                        value = st.number_input(
                            _input_label(feature),
                            value=float(default),
                            step=0.1,
                            key=f"patient_{feature}",
                        )
                    else:
                        categories = sorted(
                            str(value) for value in data.X_train[feature].dropna().unique()
                        )
                        if not categories:
                            categories = [str(default)]
                        start_index = categories.index(default) if default in categories else 0
                        value = st.selectbox(
                            _input_label(feature),
                            categories,
                            index=start_index,
                            key=f"patient_{feature}",
                        )
                with missing_area:
                    is_missing = st.checkbox(
                        "Missing",
                        value=False,
                        key=f"missing_{feature}",
                        help="Mark if the test was not ordered or the result is unavailable.",
                    )
                if submitted_values is None:
                    submitted_values = {}
                submitted_values[feature] = np.nan if is_missing else value
    submitted = st.form_submit_button("Estimate recorded outcome", type="primary")

if submitted and submitted_values is not None:
    patient = pd.DataFrame([submitted_values], columns=available_features)
    probabilities = bundle.model.predict_proba(patient)[0]
    predicted_index = int(np.argmax(probabilities))
    predicted_label = data.class_names[predicted_index]
    st.divider()
    st.subheader("Model estimate")
    st.success(f"Predicted outcome: **{predicted_label}**")
    probability_table = pd.DataFrame(
        {
            "Outcome": data.class_names,
            "Probability": probabilities,
        }
    )
    probability_chart = px.bar(
        probability_table,
        x="Outcome",
        y="Probability",
        color="Outcome",
        text=probability_table["Probability"].map(lambda value: f"{value:.1%}"),
        title="Model class probabilities",
    )
    probability_chart.update_layout(yaxis=dict(range=[0, 1], tickformat=".0%"), showlegend=False)
    st.plotly_chart(probability_chart, use_container_width=True)

    local_explanation = class_explanation(bundle, data, patient, predicted_index)
    waterfall = shap.Explanation(
        values=local_explanation.values[0],
        base_values=local_explanation.base_values[0],
        data=local_explanation.data[0],
        feature_names=bundle.feature_names,
    )
    st.subheader(f"Why the model predicted {predicted_label}")
    figure = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(waterfall, max_display=12, show=False)
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)

    impact = aggregate_shap_by_feature(
        local_explanation.values,
        bundle.feature_names,
        available_features,
    )
    top_features = impact.iloc[0].abs().sort_values(ascending=False).head(3).index
    st.markdown(f"**Top contributors for the {predicted_label} output:**")
    for feature in top_features:
        value = impact.loc[0, feature]
        direction = "increased" if value >= 0 else "decreased"
        st.markdown(f"- **{feature}** {direction} the class output.")
    st.caption(
        "The waterfall explains the Random Forest output for the predicted class; SHAP "
        "contributions are model explanations, not causal or clinical effects."
    )

    with st.expander("Background calculation walkthrough"):
        st.write(
            "1. Text is normalized and the entered values are placed in the dataset's "
            "predictor columns.\n"
            "2. Numeric values remain numeric; categorical values use the training-fitted "
            "one-hot encoding. Missing numeric results follow the selected routing or "
            "imputation strategy.\n"
            "3. Each tree in the selected Random Forest routes the encoded patient through "
            "its learned feature thresholds and contributes class votes; the forest averages "
            "those votes into the probabilities above.\n"
            "4. Tree SHAP assigns contributions to the selected class output. The waterfall "
            "starts from the expected output E[f(x)] and adds feature contributions to reach "
            "f(x)."
        )
        st.write(f"Active criterion: **{bundle.selected_criterion}**.")
        if data.summary["missing_strategy"] == "Native NaN Split":
            st.write(
                "Native numeric missing-value routing is enabled; missing categorical values "
                "are filled with the training-set most frequent category before encoding."
            )
        else:
            st.write("Numeric values use training-fold median imputation; categories use mode imputation.")
