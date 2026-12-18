import json
from pathlib import Path
import pandas as pd
import streamlit as st
from src.predict import predict_dataframe

st.set_page_config(page_title="Predict Dropout Risk", layout="wide")

st.markdown(
    """
    <style>
      .predict-hero {
        background: linear-gradient(90deg, #1d4ed8 0%, #0284c7 50%, #06b6d4 100%);
        padding: 34px 28px;
        border-radius: 16px;
        text-align: center;
        color: #ffffff;
        margin-bottom: 28px;
      }
      .predict-hero h1 { margin: 0 0 10px 0; font-size: 2.1rem; font-weight: 700; }
      .predict-hero p { margin: 0 0 18px 0; font-size: 1rem; opacity: 0.95; }
      .hero-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.22);
        padding: 6px 16px;
        border-radius: 999px;
        margin: 4px 6px;
        font-size: 0.88rem;
        font-weight: 500;
      }
      .form-card-title { font-size: 1.05rem; font-weight: 700; color: #0f172a; margin-bottom: 10px; }
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff;
        border-radius: 14px;
        padding: 16px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
        border: 1px solid #e2e8f0;
      }
      .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #1d4ed8 0%, #2563eb 100%);
        color: #ffffff;
        border: none;
        border-radius: 10px;
        padding: 12px 24px;
        font-size: 1.05rem;
        font-weight: 600;
        width: 100%;
      }
      .result-box { border-radius: 14px; padding: 20px; margin-top: 18px; text-align: center; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="predict-hero">
      <h1>Student Dropout Prediction System</h1>
      <p>Predict students who are at risk of dropping out based on academic performance, attendance patterns, and demographic data using Machine Learning.</p>
      <span class="hero-pill">ML Powered</span>
      <span class="hero-pill">Tabular ML</span>
      <span class="hero-pill">Calibrated XGBoost</span>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### Get Student Dropout Risk Prediction")

metrics_path = Path("models/metrics.json")
feature_cols = (
    json.loads(metrics_path.read_text(encoding="utf-8")).get("feature_columns", [])
    if metrics_path.exists()
    else []
)

csv_path = Path("data/raw/student_data.csv")
base_df = pd.read_csv(csv_path, sep=";") if csv_path.exists() else pd.DataFrame()
defaults = (
    base_df.reindex(columns=feature_cols).mode().iloc[0].to_dict()
    if (not base_df.empty and feature_cols)
    else {}
)

with st.form("dropout_prediction_form"):
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        with st.container(border=True):
            st.markdown('<div class="form-card-title">Academic Details</div>', unsafe_allow_html=True)
            studytime = st.selectbox(
                "Study Time",
                options=[1, 2, 3, 4],
                index=1,
                format_func=lambda x: {
                    1: "1 (< 2 hrs/week)",
                    2: "2 (2–5 hrs/week)",
                    3: "3 (5–10 hrs/week)",
                    4: "4 (> 10 hrs/week)",
                }[x],
            )
            failures = st.number_input("Past Class Failures", min_value=0, max_value=4, value=0)

    with c2:
        with st.container(border=True):
            st.markdown('<div class="form-card-title">Attendance Information</div>', unsafe_allow_html=True)
            absences = st.number_input("Number of Absences", min_value=0, max_value=93, value=4)
            age = st.number_input("Age", min_value=15, max_value=22, value=17)

    with c3:
        with st.container(border=True):
            st.markdown('<div class="form-card-title">Demographic Information</div>', unsafe_allow_html=True)
            sex_label = st.selectbox("Select Gender", ["Female", "Male"])
            internet = st.selectbox("Internet Access", ["yes", "no"], format_func=lambda x: "Yes" if x == "yes" else "No")
            schoolsup = st.selectbox("School Educational Support", ["no", "yes"], format_func=lambda x: "Yes" if x == "yes" else "No")
            famsup = st.selectbox("Family Educational Support", ["yes", "no"], format_func=lambda x: "Yes" if x == "yes" else "No")

    with st.expander("Additional Academic & Lifestyle Signals (Recommended)", expanded=True):
        e1, e2 = st.columns(2)
        higher = e1.selectbox("Wants Higher Education (higher)", ["yes", "no"], format_func=lambda x: "Yes" if x == "yes" else "No")
        goout = e2.slider("Going Out with Friends (goout)", 1, 5, 3)

        e3, e4 = st.columns(2)
        medu = e3.slider("Mother's Education (Medu, 0-4)", 0, 4, 2)
        fedu = e4.slider("Father's Education (Fedu, 0-4)", 0, 4, 2)

    st.write("")
    submitted = st.form_submit_button("Predict Dropout Risk", type="primary", use_container_width=True)

if submitted:
    if not (Path("models/calibrated_pipeline.joblib").exists() or Path("models/pipeline.joblib").exists()):
        st.error("Model file nahi mili. Admin page se Retrain karein ya `python src/train.py` chalayein.")
    else:
        row = defaults.copy()
        row.update(
            {
                "studytime": studytime,
                "failures": failures,
                "absences": absences,
                "age": age,
                "sex": "F" if sex_label == "Female" else "M",
                "internet": internet,
                "schoolsup": schoolsup,
                "famsup": famsup,
                "higher": higher,
                "goout": goout,
                "Medu": medu,
                "Fedu": fedu,
            }
        )
        inp = pd.DataFrame([row])
        if feature_cols:
            inp = inp.reindex(columns=feature_cols)

        pred = predict_dataframe(inp)
        prob = float(pred["dropout_probability"].iloc[0])
        level = str(pred["risk_level"].iloc[0])
        thresh = float(pred["decision_threshold"].iloc[0])
        flagged = bool(pred["flagged_at_threshold"].iloc[0])

        bg = "#fee2e2" if level == "High" else ("#fef3c7" if level == "Medium" else "#dcfce7")
        fg = "#991b1b" if level == "High" else ("#92400e" if level == "Medium" else "#166534")

        st.markdown(
            f"""
            <div class="result-box" style="background:{bg}; color:{fg}; border:1px solid {fg}33;">
              <h2 style="margin:0;">Risk Level: {level}</h2>
              <p style="margin:8px 0 0 0; font-size:1.2rem; font-weight:600;">
                Dropout Probability: {prob:.1%}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            f"Threshold: {thresh:.0%} | Status: {'Flagged for Review' if flagged else 'Below Threshold'} "
            "(G1 & G2 excluded; screening estimate only)"
        )