import json
import subprocess
import sys
from pathlib import Path
import streamlit as st

st.set_page_config(page_title="Admin", layout="wide")
st.title("Admin & Model Management")

metrics_path = Path("models/metrics.json")
model_path = Path("models/pipeline.joblib")

c1, c2 = st.columns(2)
c1.metric("Pipeline Exists", "Yes" if model_path.exists() else "No")
c2.metric("Metrics Exists", "Yes" if metrics_path.exists() else "No")

if st.button("Retrain XGBoost Model", type="primary"):
    with st.spinner("Training chal rahi hai..."):
        res = subprocess.run([sys.executable, "src/train.py"], capture_output=True, text=True)
    if res.returncode == 0:
        st.success("Model successfully retrain ho gaya!")
        st.code(res.stdout)
    else:
        st.error("Training fail hui:")
        st.code(res.stderr or res.stdout)

if metrics_path.exists():
    st.subheader("Current metrics.json")
    st.json(json.loads(metrics_path.read_text()))