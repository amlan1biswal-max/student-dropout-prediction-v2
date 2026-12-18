import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

CSV_PATH = Path("data/raw/student_data.csv")
TARGET_COL = "G3"
SEP = ";"
OUT_DIR = Path("models")


def find_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.20, 0.80, 61):
        preds = (probs >= t).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )


def main():
    df = pd.read_csv(CSV_PATH, sep=SEP)
    df = df.dropna(subset=[TARGET_COL]).copy()

    if TARGET_COL == "G3":
        # 1 = at-risk / dropout proxy, 0 = pass; G1 & G2 excluded to prevent leakage
        y = (df["G3"] < 10).astype(int).to_numpy()
        X = df.drop(columns=["G3", "G1", "G2"], errors="ignore")
    else:
        y_series = (
            df[TARGET_COL]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(["1", "true", "yes", "dropout"])
            if df[TARGET_COL].dtype == object
            else df[TARGET_COL].astype(int)
        )
        y = y_series.to_numpy()
        X = df.drop(columns=[TARGET_COL, "G1", "G2"], errors="ignore")

    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    raw_preprocessor = build_preprocessor(num_cols, cat_cols)
    X_train_proc = raw_preprocessor.fit_transform(X_train)
    X_val_proc = raw_preprocessor.transform(X_val)

    neg = (y_train == 0).sum()
    pos = max((y_train == 1).sum(), 1)

    # 1. Raw XGBoost (ranking / recall reference)
    xgb_raw = XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=3,
        min_child_weight=3,
        reg_lambda=2.0,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=neg / pos,
        eval_metric="aucpr",
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )
    xgb_raw.fit(X_train_proc, y_train, eval_set=[(X_val_proc, y_val)], verbose=False)
    best_n = max(int(getattr(xgb_raw, "best_iteration", 0)) + 1, 40)
    raw_pipeline = Pipeline([("preprocessor", raw_preprocessor), ("model", xgb_raw)])

    # 2. Calibrated XGBoost (scale_pos_weight=1.0 for realistic probabilities)
    cal_preprocessor = build_preprocessor(num_cols, cat_cols)
    base_cal_xgb = XGBClassifier(
        n_estimators=best_n,
        learning_rate=0.04,
        max_depth=3,
        min_child_weight=3,
        reg_lambda=2.0,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=1.0,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    calibrated_clf = CalibratedClassifierCV(
        estimator=base_cal_xgb,
        method="sigmoid",
        cv=cv,
    )
    calibrated_pipeline = Pipeline(
        [("preprocessor", cal_preprocessor), ("model", calibrated_clf)]
    )
    calibrated_pipeline.fit(X_train, y_train)

    raw_val_probs = raw_pipeline.predict_proba(X_val)[:, 1]
    cal_val_probs = calibrated_pipeline.predict_proba(X_val)[:, 1]

    best_threshold = find_best_threshold(y_val, cal_val_probs)
    val_preds = (cal_val_probs >= best_threshold).astype(int)

    low_cut = float(np.quantile(cal_val_probs, 0.35))
    high_cut = float(np.quantile(cal_val_probs, 0.75))
    low_cut = max(0.15, min(low_cut, 0.40))
    high_cut = max(low_cut + 0.20, min(high_cut, 0.75))

    metrics = {
        "rows_used": int(len(df)),
        "positive_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y_val, cal_val_probs)),
        "pr_auc": float(average_precision_score(y_val, cal_val_probs)),
        "f1_at_best_threshold": float(f1_score(y_val, val_preds, zero_division=0)),
        "best_threshold": best_threshold,
        "low_cut": low_cut,
        "high_cut": high_cut,
        "raw_brier": float(brier_score_loss(y_val, raw_val_probs)),
        "calibrated_brier": float(brier_score_loss(y_val, cal_val_probs)),
        "best_iteration": int(best_n),
        "feature_columns": X.columns.tolist(),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(raw_pipeline, OUT_DIR / "pipeline.joblib")
    joblib.dump(calibrated_pipeline, OUT_DIR / "calibrated_pipeline.joblib")
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Training complete:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()