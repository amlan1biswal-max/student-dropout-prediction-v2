import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

CALIBRATED_PATH = Path("models/calibrated_pipeline.joblib")
RAW_PATH = Path("models/pipeline.joblib")
METRICS_PATH = Path("models/metrics.json")


def load_pipeline():
    if CALIBRATED_PATH.exists():
        return joblib.load(CALIBRATED_PATH)
    return joblib.load(RAW_PATH)


def load_config() -> dict:
    if METRICS_PATH.exists():
        try:
            return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def predict_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    pipeline = load_pipeline()
    cfg = load_config()

    threshold = float(cfg.get("best_threshold", 0.5))
    low_cut = float(cfg.get("low_cut", 0.35))
    high_cut = float(cfg.get("high_cut", 0.65))
    if high_cut <= low_cut:
        high_cut = min(0.95, low_cut + 0.20)

    probs = pipeline.predict_proba(df)[:, 1]
    risk_labels = np.where(
        probs < low_cut,
        "Low",
        np.where(probs < high_cut, "Medium", "High"),
    )

    out = df.copy().reset_index(drop=True)
    out["dropout_probability"] = probs
    out["risk_level"] = risk_labels
    out["decision_threshold"] = threshold
    out["low_cut"] = low_cut
    out["high_cut"] = high_cut
    out["flagged_at_threshold"] = probs >= threshold
    return out