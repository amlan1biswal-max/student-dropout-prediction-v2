import streamlit as st

st.set_page_config(page_title="About", layout="wide")
st.title("About This System")
st.write(
    "Yeh system student dropout risk ko **XGBoost** pipeline se predict karta hai—"
    "preprocessing aur encoding ke liye `ColumnTransformer` aur class imbalance ke liye `scale_pos_weight` use hota hai."
)
st.markdown(
    """
    - **Dataset:** Semicolon-separated student CSV (`data/raw/student_data.csv`)
    - **Leakage Prevention:** `G1` aur `G2` ko training aur prediction form dono se bahar rakha gaya hai
    - **Risk Tiers:** Low (< 35%), Medium (35%–70%), High (> 70%)
    """
)