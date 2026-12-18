import json
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Student Dropout Prediction System",
    page_icon="🎓",
    layout="wide",
)

st.markdown(
    """
    <style>
      .hero {
        background: linear-gradient(115deg, #0b132b 0%, #1d3557 55%, #2563eb 100%);
        padding: 36px 40px;
        border-radius: 18px;
        color: #ffffff;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.14);
      }
      .hero h1 {
        margin: 0 0 8px 0;
        font-size: 2.1rem;
        font-weight: 700;
      }
      .hero-sub {
        font-weight: 600;
        margin-bottom: 8px;
        font-size: 1.05rem;
        opacity: 0.96;
      }
      .hero p {
        margin: 0 0 18px 0;
        opacity: 0.9;
        font-size: 1rem;
      }
      .pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        padding: 6px 14px;
        border-radius: 999px;
        margin-right: 10px;
        margin-bottom: 8px;
        font-size: 0.9rem;
        font-weight: 500;
      }
      .kpi-card {
        background: #ffffff;
        border-radius: 16px;
        padding: 22px;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.08);
        border: 1px solid #eef2f7;
      }
      .kpi-label {
        color: #475569;
        font-weight: 600;
        font-size: 0.95rem;
      }
      .kpi-val {
        color: #0f172a;
        font-size: 2rem;
        font-weight: 700;
        margin-top: 6px;
      }
      .kpi-note {
        color: #64748b;
        font-size: 0.85rem;
        margin-top: 6px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

METRICS_PATH = Path("models/metrics.json")
CALIBRATED_MODEL_PATH = Path("models/calibrated_pipeline.joblib")
RAW_MODEL_PATH = Path("models/pipeline.joblib")
CSV_PATH = Path("data/raw/student_data.csv")

metrics = {}
if METRICS_PATH.exists():
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except Exception:
        metrics = {}

students_count = metrics.get("rows_used")
if students_count is None and CSV_PATH.exists():
    students_count = len(pd.read_csv(CSV_PATH, sep=";"))

feature_cols = metrics.get("feature_columns", [])
features_count = len(feature_cols) if feature_cols else None
roc_auc = metrics.get("roc_auc")
best_threshold = metrics.get("best_threshold")
cal_brier = metrics.get("calibrated_brier")
model_label = "Calibrated XGBoost" if CALIBRATED_MODEL_PATH.exists() else "XGBoost Pipeline"

st.markdown(
    f"""
    <div class="hero">
      <h1>🎓 Student Dropout Prediction System</h1>
      <div class="hero-sub">AI Powered Educational Analytics Platform</div>
      <p>Predict student dropout risk using calibrated XGBoost, attendance &amp; demographic signals, and multi-page analytics (G1 &amp; G2 excluded to prevent leakage).</p>
      <span class="pill">📈 ROC-AUC: {f"{roc_auc:.2%}" if isinstance(roc_auc, (int, float)) else "N/A"}</span>
      <span class="pill">👥 {students_count if students_count is not None else 0} Students</span>
      <span class="pill">⚡ {model_label}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">ROC-AUC</div>
          <div class="kpi-val">{f"{roc_auc:.2%}" if isinstance(roc_auc, (int, float)) else "—"}</div>
          <div class="kpi-note">Validation ranking score</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">Students</div>
          <div class="kpi-val">{students_count if students_count is not None else "—"}</div>
          <div class="kpi-note">Records in dataset</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">Features</div>
          <div class="kpi-val">{features_count if features_count is not None else "—"}</div>
          <div class="kpi-note">Excludes G1, G2 &amp; G3</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c4:
    thresh_text = f"{best_threshold:.2f}" if isinstance(best_threshold, (int, float)) else "—"
    brier_text = f"{cal_brier:.3f}" if isinstance(cal_brier, (int, float)) else "—"
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">Threshold / Brier</div>
          <div class="kpi-val">{thresh_text}</div>
          <div class="kpi-note">Calibrated Brier: {brier_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

if not (CALIBRATED_MODEL_PATH.exists() or RAW_MODEL_PATH.exists()):
    st.warning(
        "Model artifact nahi mila. **Admin** page se retrain karein ya terminal mein `python src/train.py` chalayein."
    )

st.markdown("### Quick Navigation")
n1, n2, n3, n4, n5 = st.columns(5)
with n1:
    st.page_link("pages/5_Predict.py", label="🎯 Predict", use_container_width=True)
with n2:
    st.page_link("pages/4_Dashboard.py", label="📊 Dashboard", use_container_width=True)
with n3:
    st.page_link("pages/3_Analysis.py", label="🔎 Analysis", use_container_width=True)
with n4:
    st.page_link("pages/2_Admin.py", label="🛠️ Admin", use_container_width=True)
with n5:
    st.page_link("pages/1_About.py", label="ℹ️ About", use_container_width=True)