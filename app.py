import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

MODELS = Path(__file__).parent / "models"

st.set_page_config(page_title="Debutanizer Soft Sensor", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS / "final_model.joblib")
    scaler = joblib.load(MODELS / "scaler.joblib")
    info = json.load(open(MODELS / "feature_info.json"))
    bounds = json.load(open(MODELS / "clip_bounds.json"))
    summary = json.load(open(MODELS / "final_summary.json"))
    return model, scaler, info, bounds, summary


@st.cache_data
def load_tables():
    test = pd.read_csv(MODELS / "test_predictions.csv")
    perm = pd.read_csv(MODELS / "permutation_importance_final.csv", index_col=0)["permutation_importance"]
    sens = pd.read_csv(MODELS / "sensitivity_table_final.csv", index_col=0)
    return test, perm, sens


model, scaler, info, bounds, summary = load_artifacts()
test_df, perm_imp, sens_table = load_tables()
FEATS = sorted(info, key=lambda f: info[f]["order"])


def clip_and_scale(X):
    """Same steps as training: clip to the training IQR fences, then MinMax scale."""
    X = X[FEATS].copy()
    for f in FEATS:
        X[f] = X[f].clip(bounds[f]["lower"], bounds[f]["upper"])
    return scaler.transform(X)


def default_value(f):
    """Middle of the training range for each input, so the app starts inside the range."""
    mid = (bounds[f]["lower"] + bounds[f]["upper"]) / 2
    return float(min(1.0, max(0.0, mid)))


def predict_scaled(X):
    return float(model.predict(clip_and_scale(X))[0])


# ----------------------------------------------------------------- header
st.title("Butane Soft Sensor: Debutanizer Column")
st.caption(f"Final model: {summary['final_regression_model']} | Test R² = {summary['test_R2']:.3f} "
           f"| Test RMSE = {summary['test_RMSE']:.3f}")

tab_intro, tab_predict, tab_analysis = st.tabs(["1. Introduction", "2. Live prediction", "3. Engineering analysis"])

# ----------------------------------------------------------------- tab 1
with tab_intro:
    st.header("Problem")
    st.write(
        "In a debutanizer column, butane (C4) is separated from the heavier naphtha. Butane left in the "
        "bottom product is lost LPG and makes the naphtha off-specification. Bottom butane is measured by a "
        "gas chromatograph with a long analyzer delay, so operators learn about a problem too late."
    )
    st.header("What this tool does")
    st.write(
        "It estimates bottom butane content from seven fast process measurements that are already available "
        "on the column. Operators can change the inputs and see the predicted butane instantly, and the "
        "engineering analysis tab explains how the model behaves."
    )
    st.header("System boundary")
    st.write("Feed in, overhead and bottom products out, with reflux returned to the top of the column.")
    st.header("Inputs and output")
    st.table(pd.DataFrame([
        {"Symbol": f, "Variable": info[f]["label"], "Original unit": info[f]["unit"]} for f in FEATS
    ]))
    st.write("Output: bottom butane content (y), on a scaled 0 to 1 range.")
    st.header("Important limitations")
    st.warning(
        "All values in this app are min-max scaled to 0 to 1, so the real units cannot be recovered. "
        "Read the results as trends across the operating range. The model is accurate only within the "
        "conditions of its training data, and its test accuracy is limited (see the Analysis tab)."
    )

# ----------------------------------------------------------------- tab 2
with tab_predict:
    st.header("Enter process values")
    st.write("Each slider is a scaled value from 0 (lowest in the data) to 1 (highest in the data).")
    values = {}
    cols = st.columns(2)
    for i, f in enumerate(FEATS):
        with cols[i % 2]:
            values[f] = st.slider(
                f"{info[f]['label']} ({f}, {info[f]['unit']}, scaled 0 to 1)",
                0.0, 1.0, default_value(f), 0.001, key=f"s_{f}",
            )

    X_in = pd.DataFrame([values])
    outside = [f for f in FEATS
               if values[f] < bounds[f]["lower"] or values[f] > bounds[f]["upper"]]
    if outside:
        st.info("These inputs are outside the training range and are clipped to it before prediction: "
                + ", ".join(info[f]["label"] for f in outside))

    pred = predict_scaled(X_in)
    st.metric("Predicted bottom butane (scaled 0 to 1)", f"{pred:.3f}")
    st.caption("Expected error: about ±0.19 (RMSE on the held-out test period). Treat the prediction as a "
               "trend indicator, not a replacement for the lab analysis.")

# ----------------------------------------------------------------- tab 3
with tab_analysis:
    st.header("Parity plot and residuals (held-out test period)")
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(5, 5))
        lo = min(test_df.actual_y.min(), test_df.predicted_y.min())
        hi = max(test_df.actual_y.max(), test_df.predicted_y.max())
        ax.scatter(test_df.actual_y, test_df.predicted_y, s=8, alpha=0.5)
        ax.plot([lo, hi], [lo, hi], "r--", label="perfect prediction")
        ax.set_xlabel("Actual butane (scaled)")
        ax.set_ylabel("Predicted butane (scaled)")
        ax.set_title("Parity plot")
        ax.legend()
        st.pyplot(fig)
    with col2:
        res = test_df.actual_y - test_df.predicted_y
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(res.values, lw=0.8)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("Test sample index")
        ax.set_ylabel("Residual (scaled)")
        ax.set_title("Residuals over time")
        st.pyplot(fig)
    st.write(
        "Points on the red line would be perfect predictions. The spread around the line is the model error. "
        "In the residual plot, long runs of positive or negative residuals mean the model misses a slow effect "
        "or a change in operating conditions. The residuals here stay on one side for long stretches, which "
        "agrees with the high residual autocorrelation found in the analysis."
    )

    st.header("Feature importance (permutation, test period)")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    perm_imp.sort_values().plot.barh(ax=ax, color="tab:purple")
    ax.set_xlabel("Drop in R² when the input is shuffled")
    st.pyplot(fig)
    st.write(
        "The 6th tray temperature (u5) matters most. Reflux flow (u3) is second. Top temperature (u1) and top "
        "pressure (u2) have small effects. Inputs with negative values (u4, u6, u7) do not carry reliable "
        "information for this model. The two bottom temperatures are almost identical (correlation 0.99), so "
        "their individual effects cannot be separated."
    )

    st.header("Sensitivity trends (how predicted butane changes with each input)")
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, row in sens_table.iterrows():
        ax.plot([float(c) for c in sens_table.columns], row.values, marker="o", label=name)
    ax.set_xlabel("Input value (scaled)")
    ax.set_ylabel("Average predicted butane (scaled)")
    ax.legend(fontsize=7, loc="best")
    st.pyplot(fig)
    st.write(
        "Reflux flow and the 6th tray temperature both lower predicted bottom butane as they increase. This "
        "agrees with distillation principles: more reflux improves rectification, and a hotter 6th tray strips "
        "more light material up the column. The bottom temperature curves move in opposite directions, which "
        "is a sign of collinearity, so neither should be read on its own. Top temperature rises only at the top "
        "end of its range, so that part of the curve is uncertain."
    )
