"""Outcome-level feature explanations and model methodology."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.tree import plot_tree

from src.model_engine import aggregate_shap_by_feature, class_explanation


data = st.session_state["prepared_data"]
bundle = st.session_state["model_bundle"]

st.title("Progression & Biomarker Insights")
st.caption(f"Source: {st.session_state['source_name']} · Outcome: `{data.target_column}`")
if len(data.class_names) == 2 and any(
    "stage not recorded" in name.lower() for name in data.class_names
):
    st.warning(
        "This dataset records CKD vs. no CKD, not CKD stages or longitudinal progression. "
        "The outcome-level charts below explain these recorded classes only; they do not "
        "estimate Stage 1–5 or future disease progression."
    )

st.subheader("Outcome-level biomarker drivers")
class_name = st.selectbox("Choose an outcome class", data.class_names)
class_index = data.class_names.index(class_name)
sample_rows = data.X_test.iloc[: min(100, len(data.X_test))]
explanation = class_explanation(bundle, data, sample_rows, class_index)
clinical_shap = aggregate_shap_by_feature(
    explanation.values,
    bundle.feature_names,
    list(data.X_train.columns),
)
shap_table = (
    pd.DataFrame(
        {
            "Biomarker": clinical_shap.columns,
            "Mean |SHAP|": clinical_shap.abs().mean(axis=0).values,
        }
    )
    .sort_values("Mean |SHAP|", ascending=True)
    .tail(20)
)
shap_chart = px.bar(
    shap_table,
    x="Mean |SHAP|",
    y="Biomarker",
    orientation="h",
    title=f"Mean absolute SHAP impact for {class_name}",
    color="Mean |SHAP|",
    color_continuous_scale="Teal",
)
shap_chart.update_layout(yaxis_title=None, coloraxis_showscale=False)
st.plotly_chart(shap_chart, use_container_width=True)
st.caption(
    "SHAP values here explain the model's output for this outcome class. "
    "Contributions for one-hot encoded categories are summed back to the clinical input feature."
)

st.subheader("Compare a feature across outcome classes")
feature_choices = data.numeric_features + data.categorical_features
if feature_choices:
    feature = st.selectbox("Feature", feature_choices)
    plot_data = data.X_train[[feature]].copy()
    plot_data["Outcome"] = data.y_train.map(lambda label: data.class_names[int(label)]).values
    if feature in data.numeric_features:
        plot_data[feature] = pd.to_numeric(plot_data[feature], errors="coerce")
        chart = px.violin(
            plot_data,
            x="Outcome",
            y=feature,
            box=True,
            points="outliers",
            title=f"{feature} by recorded outcome",
        )
    else:
        chart = px.histogram(
            plot_data,
            x=feature,
            color="Outcome",
            barmode="group",
            title=f"{feature} by recorded outcome",
        )
    st.plotly_chart(chart, use_container_width=True)

st.divider()
st.header("How the model works")

with st.expander("Preprocessing summary", expanded=True):
    summary = data.summary
    left, right, third = st.columns(3)
    left.metric("Rows before cleaning", summary["rows_before"])
    right.metric("Rows used", summary["rows_after"])
    third.metric("Rows removed", summary["rows_removed"])
    st.write(
        "Column names and string values are trimmed and lowercased. Empty strings, `?`, "
        "`NA`, `null`, and related tokens become missing values. Missing outcome rows and "
        "predictive ID columns are excluded."
    )
    st.write(f"**Outcome mapping:** {data.label_mapping}")
    st.write(f"**Numeric features:** {', '.join(data.numeric_features) or 'None'}")
    st.write(f"**Categorical features:** {', '.join(data.categorical_features) or 'None'}")
    st.write(f"**Missing-value mode:** {summary['missing_strategy']}")
    st.write(f"**Split:** {summary['split']}")
    st.markdown("**Pipeline log**")
    for step in summary["preprocessing_steps"]:
        st.markdown(f"- {step}")
    missing_table = (
        pd.Series(summary["missing_percentages"], name="Missing (%)")
        .sort_values(ascending=False)
        .rename_axis("Feature")
        .reset_index()
    )
    st.dataframe(missing_table, hide_index=True, use_container_width=True)
    st.caption(
        "The transformer is fit inside each training fold to prevent preprocessing "
        "information from leaking from validation or test rows."
    )

with st.expander("Gini vs. Entropy cross-validation benchmark", expanded=True):
    comparison = bundle.comparison.copy()
    display = pd.DataFrame(
        {
            "Accuracy": comparison["Accuracy"].map(lambda value: f"{value:.3f}"),
            "Macro F1": comparison["Macro F1"].map(lambda value: f"{value:.3f}"),
            "Precision": comparison["Precision"].map(lambda value: f"{value:.3f}"),
            "Recall": comparison["Recall"].map(lambda value: f"{value:.3f}"),
            "ROC-AUC": comparison["ROC-AUC"].map(lambda value: f"{value:.3f}"),
            "Mean fit time (s)": comparison["Fit Time (s)"].map(lambda value: f"{value:.3f}"),
            "Active model": [
                "Selected" if criterion == bundle.selected_criterion else ""
                for criterion in comparison.index
            ],
        }
    )
    st.dataframe(display, use_container_width=True)
    st.success(f"Selected: {bundle.selected_criterion}. {bundle.selection_reason}")
    st.write(
        "Both criteria were evaluated with the same stratified folds. Auto-select maximizes "
        "mean Macro F1, using mean macro Recall to break a tie. Manual modes still show the "
        "benchmark but train the requested criterion."
    )
    gini_col, entropy_col = st.columns(2)
    with gini_col:
        st.markdown("**Gini impurity**")
        st.latex(r"G = 1 - \sum_i p_i^2")
    with entropy_col:
        st.markdown("**Information entropy**")
        st.latex(r"H = -\sum_i p_i \log_2 p_i")
    st.markdown("**Held-out test metrics for the active model**")
    st.dataframe(
        pd.DataFrame(
            [{"Metric": name, "Test score": f"{value:.3f}"} for name, value in bundle.test_metrics.items()]
        ),
        hide_index=True,
        use_container_width=True,
    )

with st.expander("Random Forest parameters and one-tree viewer"):
    st.write(
        "- **n_estimators:** number of trees; more trees can stabilize predictions at "
        "additional compute cost.\n"
        "- **max_depth:** maximum depth of each tree; a lower cap constrains complexity.\n"
        "- **max_features:** `sqrt` features are considered at each split to decorrelate trees.\n"
        "- **bootstrap:** each tree is fit on a bootstrap sample drawn from the training rows."
    )
    fitted_preprocessor = bundle.model.named_steps["preprocessor"]
    transformed_names = fitted_preprocessor.get_feature_names_out()
    forest = bundle.model.named_steps["classifier"]
    figure, axis = plt.subplots(figsize=(20, 10))
    plot_tree(
        forest.estimators_[0],
        feature_names=transformed_names,
        class_names=data.class_names,
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=7,
        ax=axis,
    )
    axis.set_title("First fitted tree (display truncated to depth 3)")
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)
    st.caption(
        "The displayed tree is capped for readability; the actual forest uses the selected "
        "maximum depth. Numeric split thresholds are in the dataset's recorded units."
    )
