from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Analysis", layout="wide")
st.title("Dataset Analysis")

csv_path = Path("data/raw/student_data.csv")
if not csv_path.exists():
    st.warning("`data/raw/student_data.csv` nahi mila.")
    st.stop()

df = pd.read_csv(csv_path, sep=";")
st.write(f"Rows: **{len(df)}**, Columns: **{len(df.columns)}**")

num_cols = df.select_dtypes(include="number").columns.tolist()
if num_cols:
    selected = st.selectbox("Numeric column distribution", num_cols)
    st.bar_chart(df[selected].value_counts().sort_index())

st.dataframe(df.head(25), use_container_width=True)