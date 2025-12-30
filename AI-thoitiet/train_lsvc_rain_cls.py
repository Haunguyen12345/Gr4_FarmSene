#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train a Linear SVM classifier (LinearSVC) to predict whether NEXT MONTH will have rain (yes/no)
from daily weather features aggregated to monthly.
- Input CSV columns (daily): Date,T2M,T2M_MAX,T2M_MIN,RH2M,PRECTOTCORR,T2MDEW,GWETTOP,GWETROOT,TS,ALLSKY_SFC_SW_DWN,EVPTRNS,WS2M,WD2M
- Aggregation: monthly sum for precipitation; monthly mean for other variables
- Target: 1 if next-month PRECTOTCORR >= --rain_threshold_mm (default 1.0 mm), else 0
- Uses last --window_years years (default 5)
- Saves: model, metrics, confusion_matrix, test_predictions
"""
import argparse
import json
from pathlib import Path
from typing import Tuple, Dict

import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV

DATE_COL = "Date"
TARGET_DAILY = "PRECTOTCORR"
FEATURE_COLS = [
    "T2M","T2M_MAX","T2M_MIN","RH2M","PRECTOTCORR","T2MDEW","GWETTOP","GWETROOT",
    "TS","ALLSKY_SFC_SW_DWN","EVPTRNS","WS2M","WD2M"
]

def month_sin_cos(idx: pd.DatetimeIndex) -> pd.DataFrame:
    m = idx.month.values
    sin = np.sin(2 * np.pi * m / 12)
    cos = np.cos(2 * np.pi * m / 12)
    return pd.DataFrame({"month_sin": sin, "month_cos": cos}, index=idx)

def safe_read_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    if DATE_COL not in df.columns:
        raise ValueError(f"Missing '{DATE_COL}' in {path}")
    for c in FEATURE_COLS:
        if c not in df.columns:
            raise ValueError(f"Missing '{c}' in {path}")
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.sort_values(DATE_COL).set_index(DATE_COL)
    return df

def last_n_years(df: pd.DataFrame, n_years: int) -> pd.DataFrame:
    if df.empty: return df
    end = df.index.max()
    start = end - pd.DateOffset(years=n_years)
    return df.loc[df.index > start]

def daily_to_monthly(df: pd.DataFrame) -> pd.DataFrame:
    agg = {col: "mean" for col in FEATURE_COLS}
    agg[TARGET_DAILY] = "sum"
    monthly = df[FEATURE_COLS].resample("MS").agg(agg)
    return monthly

def build_supervised(monthly: pd.DataFrame, rain_threshold_mm: float) -> Tuple[pd.DataFrame, pd.Series]:
    # features
    seas = month_sin_cos(monthly.index)
    # lags for precip (1..3 + 12)
    for lag in [1,2,3]:
        monthly[f"PRECTOTCORR_lag{lag}"] = monthly[TARGET_DAILY].shift(lag)
    monthly["PRECTOTCORR_lag12"] = monthly[TARGET_DAILY].shift(12)
    # 1-month lag for covariates
    for col in ["T2M","T2M_MAX","T2M_MIN","RH2M","T2MDEW","GWETTOP","GWETROOT","TS","ALLSKY_SFC_SW_DWN","EVPTRNS","WS2M","WD2M"]:
        monthly[f"{col}_lag1"] = monthly[col].shift(1)
    X = pd.concat([monthly, seas], axis=1)

    # target: will next month have rain?
    next_month_precip = monthly[TARGET_DAILY].shift(-1)
    y = (next_month_precip >= rain_threshold_mm).astype("float32")

    df_sup = X.copy()
    df_sup["y"] = y
    df_sup = df_sup.dropna()
    y = df_sup.pop("y").astype(int)
    X = df_sup
    return X, y

def time_split_train_test(X: pd.DataFrame, y: pd.Series, test_months: int = 12):
    if len(X) <= test_months:
        raise ValueError("Not enough data to keep test months. Provide > 24 monthly rows.")
    X_train, X_test = X.iloc[:-test_months].copy(), X.iloc[-test_months:].copy()
    y_train, y_test = y.iloc[:-test_months].copy(), y.iloc[-test_months:].copy()
    return X_train, X_test, y_train, y_test

def build_pipeline(class_weight="balanced") -> Pipeline:
    base = LinearSVC(random_state=42, dual=False, class_weight=class_weight, max_iter=20000)
    pipe = Pipeline([("scaler", StandardScaler(with_mean=True, with_std=True)), ("clf", base)])
    return pipe

def tune_and_fit(pipe: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, calibrate: bool):
    params = {
        "clf__C": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
    }
    tscv = TimeSeriesSplit(n_splits=5)
    search = GridSearchCV(pipe, param_grid=params, cv=tscv, scoring="f1", n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    if calibrate:
        # probability calibration (sigmoid) for better thresholding
        best = CalibratedClassifierCV(best, cv=5, method="sigmoid")
        best.fit(X_train, y_train)
    return best

def evaluate(model, X_train, y_train, X_test, y_test, threshold: float = 0.5, calibrated: bool = False) -> Dict[str, float]:
    # get scores
    if calibrated and hasattr(model, "predict_proba"):
        p_tr = model.predict_proba(X_train)[:,1]
        p_te = model.predict_proba(X_test)[:,1]
        yhat_tr = (p_tr >= threshold).astype(int)
        yhat_te = (p_te >= threshold).astype(int)
        try:
            auc = roc_auc_score(y_test, p_te)
        except Exception:
            auc = float("nan")
    else:
        # use decision_function; threshold at 0
        s_tr = model.decision_function(X_train)
        s_te = model.decision_function(X_test)
        yhat_tr = (s_tr >= 0).astype(int)
        yhat_te = (s_te >= 0).astype(int)
        try:
            auc = roc_auc_score(y_test, s_te)
        except Exception:
            auc = float("nan")

    metrics = {
        "train_acc": accuracy_score(y_train, yhat_tr),
        "train_precision": precision_score(y_train, yhat_tr, zero_division=0),
        "train_recall": recall_score(y_train, yhat_tr, zero_division=0),
        "train_f1": f1_score(y_train, yhat_tr, zero_division=0),
        "test_acc": accuracy_score(y_test, yhat_te),
        "test_precision": precision_score(y_test, yhat_te, zero_division=0),
        "test_recall": recall_score(y_test, yhat_te, zero_division=0),
        "test_f1": f1_score(y_test, yhat_te, zero_division=0),
        "test_auc": auc,
    }
    return metrics, yhat_te

def main():
    ap = argparse.ArgumentParser(description="Train LinearSVC to classify next-month rain (yes/no)")
    ap.add_argument("--csv1", type=str, default="Mekong_Agri_CSV/CaMau_Full_Agri_2015_2024.csv")
    ap.add_argument("--csv2", type=str, default="Mekong_Agri_CSV/CanTho_Full_Agri_2015_2024.csv")
    ap.add_argument("--out", type=str, default="./outputs_cls")
    ap.add_argument("--window_years", type=int, default=5, help="How many latest years to keep (default 5)")
    ap.add_argument("--test_months", type=int, default=12)
    ap.add_argument("--rain_threshold_mm", type=float, default=1.0, help="Threshold for next-month rain (>= threshold => rain)")
    ap.add_argument("--calibrate", action="store_true", help="Use probability calibration (sigmoid)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def run_one(csv_path: str, tag: str):
        print(f"\n===== {tag}: {csv_path} =====")
        df = safe_read_csv(csv_path)
        df_full_min, df_full_max = df.index.min().date(), df.index.max().date()
        df = last_n_years(df, args.window_years)
        print(f"Range in CSV (full): {df_full_min} → {df_full_max}")
        print(f"Range after {args.window_years}y slice: {df.index.min().date()} → {df.index.max().date()}")

        monthly = daily_to_monthly(df)
        X, y = build_supervised(monthly, args.rain_threshold_mm)

        X_train, X_test, y_train, y_test = time_split_train_test(X, y, test_months=args.test_months)

        pipe = build_pipeline(class_weight="balanced")
        model = tune_and_fit(pipe, X_train, y_train, calibrate=args.calibrate)

        calibrated = bool(args.calibrate)
        metrics, yhat_te = evaluate(model, X_train, y_train, X_test, y_test, calibrated=calibrated)

        # Save artifacts
        joblib.dump(model, out_dir / f"{tag}_linear_svc.joblib")
        with open(out_dir / f"{tag}_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        cm = confusion_matrix(y_test, yhat_te)
        pd.DataFrame(cm, index=["true_0","true_1"], columns=["pred_0","pred_1"]).to_csv(out_dir / f"{tag}_confusion_matrix.csv")
        pd.DataFrame({
            "month": X_test.index,
            "y_true_next_month_rain": y_test.values,
            "y_pred_label": yhat_te,
        }).to_csv(out_dir / f"{tag}_test_predictions.csv", index=False)

        print("Metrics:")
        for k,v in metrics.items():
            try:
                print(f"  {k}: {v:.4f}")
            except Exception:
                print(f"  {k}: {v}")
        print(f"Artifacts saved to: {out_dir.resolve()}")

    run_one(args.csv1, "dataset1")
    run_one(args.csv2, "dataset2")

if __name__ == "__main__":
    main()
