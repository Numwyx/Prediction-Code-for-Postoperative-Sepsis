# -*- coding: utf-8 -*-
# Streamlit App for Sepsis Risk Prediction (Level-2 Model Only)

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import streamlit.components.v1 as components

# =============================
# Paths (relative)
# =============================
MODEL_PATH = "meta_lr_cv.pkl"

# =============================
# Feature definitions
# =============================
FEATURE_ORDER = [
    "Apacheii", "SOFA", "Temp", "Surgical_Type", "Surgical_Approach",
    "BUN", "Surgical_Segment", "SBP", "Platelets", "INR", "CCI", "VP_Use"
]

DISPLAY_NAME = {
    "Apacheii": "APACHE-II (score)",
    "SOFA": "SOFA (score)",
    "Temp": "Temp (°C)",
    "Surgical_Type": "Surgical Type",
    "Surgical_Approach": "Surgical Approach",
    "BUN": "BUN (mg/dL)",
    "Surgical_Segment": "Surgical Segment",
    "SBP": "SBP (mmHg)",
    "Platelets": "Platelets (10^9/L)",
    "INR": "INR (ratio)",
    "CCI": "CCI (score)",
    "VP_Use": "VP-Use",
}

# Categorical variables
CAT_LABELS = {
    "Surgical_Type": {1: "Fusion", 2: "Non-Fusion"},
    "Surgical_Approach": {1: "Anterior", 2: "Posterior", 3: "Anterior + Posterior"},
    "Surgical_Segment": {1: "<4 Segments", 2: "4-8 Segments", 3: ">8 Segments"},
    "VP_Use": {0: "None-Use", 1: "Use"},
}
CAT_LABEL2CODE = {col: {v: k for k, v in d.items()} for col, d in CAT_LABELS.items()}

# Numeric ranges (min, max, default)
NUMERIC_RANGES = {
    "Apacheii": (0, 71, 18),
    "SOFA": (0, 24, 5),
    "Temp": (30, 45, 38.1),
    "BUN": (0, 40, 16),
    "SBP": (0, 200, 90),
    "Platelets": (0, 1000, 200),
    "INR": (0, 10, 1.4),
    "CCI": (0, 25, 4),
}

# =============================
# Load model
# =============================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

meta_model = load_model()

# =============================
# Streamlit layout
# =============================
st.set_page_config(page_title="Sepsis Risk Calculator", layout="wide")
st.title("🧠 Sepsis Risk Calculator (Level-2 Model)")

# Sidebar inputs
st.sidebar.header("⚙️ Input Parameters")
inputs = {}
for feat in FEATURE_ORDER:
    if feat in CAT_LABELS:
        labels = list(CAT_LABELS[feat].values())
        default = labels[0]
        selected = st.sidebar.selectbox(DISPLAY_NAME[feat], labels, index=0)
        inputs[feat] = CAT_LABEL2CODE[feat][selected]
    else:
        lo, hi, default = NUMERIC_RANGES[feat]
        inputs[feat] = st.sidebar.number_input(DISPLAY_NAME[feat], min_value=lo, max_value=hi, value=default)

go = st.sidebar.button("🔮 Predict", type="primary")

# =============================
# Prediction
# =============================
def build_input_df(inputs_dict):
    row = {c: inputs_dict[c] for c in FEATURE_ORDER}
    return pd.DataFrame([row], columns=FEATURE_ORDER)

def predict(X):
    p_hat = float(meta_model.predict_proba(X)[0, 1])
    try:
        logit = float(meta_model.decision_function(X)[0])
    except Exception:
        p = np.clip(p_hat, 1e-12, 1 - 1e-12)
        logit = float(np.log(p / (1 - p)))
    return p_hat, logit

# =============================
# SHAP Explainer
# =============================
@st.cache_resource
def build_explainer():
    try:
        expl = shap.LinearExplainer(meta_model, np.zeros((1, len(FEATURE_ORDER))))
    except Exception:
        expl = shap.KernelExplainer(lambda X: meta_model.predict_proba(pd.DataFrame(X, columns=FEATURE_ORDER))[:, 1],
                                    np.zeros((1, len(FEATURE_ORDER))))
    return expl

explainer = build_explainer()

# =============================
# Main output
# =============================
if go:
    X_input = build_input_df(inputs)
    p_hat, logit = predict(X_input)

    st.subheader("🎯 Sepsis Probability")
    st.metric("Sepsis probability (Level-2)", f"{p_hat:.1%}")
    st.caption(f"Logit = {logit:.3f}")

    st.divider()
    st.subheader("📊 SHAP Force Plot (Level-2 Model)")

    try:
        shap_values = explainer(X_input)
        base = float(np.ravel(shap_values.base_values)[0])
        values = np.ravel(shap_values.values)
    except Exception:
        try:
            shap_values = explainer.shap_values(X_input)
            if isinstance(shap_values, list):
                values = np.array(shap_values[1][0])
            else:
                values = np.array(shap_values[0])
            base = float(getattr(meta_model, "intercept_", [[0]])[0][0])
        except:
            values = None

    if values is not None:
        features_2dec = np.round(X_input.iloc[0].values.astype(float), 2)
        shap.force_plot(
            base_value=base,
            shap_values=values,
            features=features_2dec,
            feature_names=FEATURE_ORDER,
            matplotlib=True,
            show=False
        )
        plt.tight_layout()
        st.pyplot(bbox_inches='tight', pad_inches=0)
    else:
        st.info("SHAP plot unavailable.")
else:
    st.info("Enter parameters on the left and click **Predict**.")