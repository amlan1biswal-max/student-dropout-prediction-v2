from pathlib import Path
import pandas as pd
import streamlit as st
from src.predict import predict_dataframe

st.set_page_config(page_title="Dashboard", layout="wide")
st.title("Risk Dashboard")

model_path = Path("models/pipeline.joblib")
csv_path = Path("data/raw/student_data.csv")

if not model_path.exists() or not csv_path.exists():
    st.warning("Pehle `models/pipeline.joblib` aur `data/raw/student_data.csv` verify karein.")
    st.stop()

df = pd.read_csv(csv_path, sep=";")
pred = predict_dataframe(df)

counts = pred["risk_level"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
c1, c2, c3 = st.columns(3)
c1.metric("Low Risk", int(counts["Low"]))
c2.metric("Medium Risk", int(counts["Medium"]))
c3.metric("High Risk", int(counts["High"]))

st.bar_chart(counts)
st.dataframe(pred[["risk_level", "dropout_probability"]].head(30), use_container_width=True)