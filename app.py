"""
app.py — Stroke Risk Prediction Streamlit App
Loads the pre-trained Random Forest pipeline saved by train.py.

Usage:
    python train.py      # once, to create model/stroke_pipeline.pkl
    streamlit run app.py
"""

import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from pathlib import Path

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Stroke Risk Predictor", page_icon="🧠", layout="wide")

def engineer_features(df):
    # Must stay identical to engineer_features() in train.py
    df = df.copy()
    df["glucose_risk"] = pd.cut(
        df["avg_glucose_level"], bins=[0, 100, 125, 999],
        labels=["Normal", "Prediabetic", "Diabetic"]
    ).astype(str)
    df["bmi_category"] = pd.cut(
        df["bmi"], bins=[0, 18.5, 25, 30, 999],
        labels=["Underweight", "Normal", "Overweight", "Obese"]
    ).astype(str)
    df["age_group"] = pd.cut(
        df["age"], bins=[0, 40, 55, 65, 999],
        labels=["Under40", "40to55", "55to65", "Over65"]
    ).astype(str)
    df["comorbidity_score"]   = df["hypertension"].astype(int) + df["heart_disease"].astype(int)
    df["age_x_hypertension"]  = df["age"] * df["hypertension"]
    df["age_x_heart_disease"] = df["age"] * df["heart_disease"]
    return df

@st.cache_resource(show_spinner="Loading model...")
def load_model():
    path = Path("model/stroke_pipeline.pkl")
    if not path.exists():
        st.error("model/stroke_pipeline.pkl not found. Run `python train.py` first.")
        st.stop()
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle["preprocessor"], bundle["model"], bundle["threshold"]

def risk_tier(p):
    if p < 0.20:  return "Low",      "#27ae60", "✅"
    elif p < 0.50: return "Moderate", "#f39c12", "⚠️"
    else:          return "High",     "#e74c3c", "🚨"

def draw_gauge(prob):
    fig, ax = plt.subplots(figsize=(4, 2.2), subplot_kw={"aspect": "equal"})
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    theta = np.linspace(np.pi, 0, 200)
    ax.plot(np.cos(theta), np.sin(theta), color="#e0e0e0", linewidth=18, solid_capstyle="round")
    _, color, _ = risk_tier(prob)
    theta_fill = np.linspace(np.pi, np.pi - prob * np.pi, 200)
    ax.plot(np.cos(theta_fill), np.sin(theta_fill), color=color, linewidth=18, solid_capstyle="round")
    angle = np.pi - prob * np.pi
    ax.annotate("", xy=(0.6*np.cos(angle), 0.6*np.sin(angle)), xytext=(0,0),
                arrowprops=dict(arrowstyle="-|>", color="#2c3e50", lw=2))
    ax.plot(0, 0, "o", color="#2c3e50", markersize=8)
    ax.text(0, -0.25, f"{prob:.1%}", ha="center", va="center", fontsize=18, fontweight="bold", color=color)
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-0.4, 1.1); ax.axis("off")
    return fig

def draw_factors(row):
    factors = {
        "Age":           min(row["age"] / 100, 1.0),
        "Avg Glucose":   min((row["avg_glucose_level"] - 50) / 250, 1.0),
        "BMI":           min((row["bmi"] - 10) / 50, 1.0),
        "Hypertension":  float(row["hypertension"]),
        "Heart Disease": float(row["heart_disease"]),
        "Comorbidities": (row["hypertension"] + row["heart_disease"]) / 2,
    }
    vals = list(factors.values())
    colors = ["#e74c3c" if v > 0.6 else "#f39c12" if v > 0.3 else "#27ae60" for v in vals]
    fig, ax = plt.subplots(figsize=(4, 3))
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    ax.barh(list(factors.keys()), vals, color=colors, edgecolor="white", height=0.6)
    ax.set_xlim(0, 1); ax.set_xlabel("Relative Risk Level", fontsize=9)
    ax.set_title("Key Risk Factors", fontsize=10, fontweight="bold", pad=8)
    ax.tick_params(labelsize=9); ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    return fig

preprocessor, model, threshold = load_model()

st.title("🧠 Stroke Risk Predictor")
st.markdown("Enter patient information below to estimate stroke risk. This tool is for **educational and research purposes only** and is not a medical device.")
st.divider()

col_inputs, col_results = st.columns([1, 1], gap="large")

with col_inputs:
    st.subheader("Patient Information")
    c1, c2 = st.columns(2)
    with c1:
        age          = st.slider("Age", 1, 100, 55)
        gender       = st.selectbox("Gender", ["Male", "Female"])
        ever_married = st.selectbox("Ever Married", ["Yes", "No"])
        work_type    = st.selectbox("Work Type", ["Private","Self-employed","Govt_job","children","Never_worked"])
    with c2:
        residence     = st.selectbox("Residence Type", ["Urban", "Rural"])
        smoking       = st.selectbox("Smoking Status", ["never smoked","formerly smoked","smokes","Unknown"])
        hypertension  = st.checkbox("Hypertension")
        heart_disease = st.checkbox("Heart Disease")
    st.markdown("**Clinical Measurements**")
    c3, c4 = st.columns(2)
    with c3:
        glucose = st.slider("Avg Glucose Level (mg/dL)", 50.0, 300.0, 100.0, step=0.5)
    with c4:
        bmi_val = st.slider("BMI", 10.0, 60.0, 25.0, step=0.1)
    predict_btn = st.button("Calculate Risk", type="primary", use_container_width=True)

with col_results:
    st.subheader("Risk Assessment")
    if predict_btn:
        row = {"age": age, "gender": gender, "hypertension": int(hypertension),
               "heart_disease": int(heart_disease), "ever_married": ever_married,
               "work_type": work_type, "Residence_type": residence,
               "avg_glucose_level": glucose, "bmi": bmi_val, "smoking_status": smoking}
        X_proc = preprocessor.transform(engineer_features(pd.DataFrame([row])))
        prob   = float(model.predict_proba(X_proc)[0, 1])
        tier, color, icon = risk_tier(prob)

        st.pyplot(draw_gauge(prob), use_container_width=False)
        st.markdown(
            f"<div style='text-align:center;padding:10px;border-radius:8px;"
            f"background:{color}22;border:2px solid {color};'>"
            f"<span style='font-size:24px'>{icon}</span>"
            f"<span style='font-size:20px;font-weight:bold;color:{color}'> {tier} Risk</span></div>",
            unsafe_allow_html=True)
        st.markdown("")
        st.pyplot(draw_factors(row), use_container_width=False)

        with st.expander("What does this mean?"):
            msgs = {
                "Low":      "This patient profile shows **low relative stroke risk**. Maintaining a healthy lifestyle and routine checkups are recommended.",
                "Moderate": "This patient profile shows **moderate stroke risk**. Factors such as glucose levels, BMI, or cardiovascular history may warrant closer monitoring.",
                "High":     "This patient profile shows **elevated stroke risk**. Multiple high-risk factors are present. Closer clinical evaluation and preventive intervention are recommended.",
            }
            st.markdown(msgs[tier])
        st.caption("⚠️ For educational purposes only. Not validated for clinical use.")
    else:
        st.info("Fill in patient details and click **Calculate Risk** to see the assessment.")

st.divider()
st.caption("Model: Random Forest | Dataset: Kaggle Stroke Prediction | Built by Ansh Patel — github.com/anshcpatel11")
