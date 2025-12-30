#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train a DAILY Linear SVM classifier (LinearSVC) to predict rain (yes/no) for a day,
using 5 years of daily weather with lags & rolling features.

Target (binary): rain_today = 1 if PRECTOTCORR >= --rain_threshold_mm (default 1.0 mm), else 0.

Input CSV (daily columns required):
Date,T2M,T2M_MAX,T2M_MIN,RH2M,PRECTOTCORR,T2MDEW,GWETTOP,GWETROOT,TS,ALLSKY_SFC_SW_DWN,EVPTRNS,WS2M,WD2M

Saves:
  - model: *_daily_linear_svc.joblib
  - metrics: *_daily_metrics.json
  - confusion_matrix: *_daily_confusion_matrix.csv
  - test_predictions: *_daily_test_predictions.csv
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score
)
from sklearn.calibration import CalibratedClassifierCV

DATE_COL = "Date"
TARGET_DAILY = "PRECTOTCORR"
FEATURE_COLS = [
    "T2M","T2M_MAX","T2M_MIN","RH2M","PRECTOTCORR","T2MDEW","GWETTOP","GWETROOT",
    "TS","ALLSKY_SFC_SW_DWN","EVPTRNS","WS2M","WD2M"
]

def read_daily_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    for c in [DATE_COL] + FEATURE_COLS:
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}' in {path}")
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.sort_values(DATE_COL).set_index(DATE_COL)
    return df

def last_n_years_daily(df: pd.DataFrame, n_years: int) -> pd.DataFrame:
    if df.empty: return df
    end = df.index.max()
    start = end - pd.DateOffset(years=n_years)
    return df.loc[df.index > start]

def add_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    # day-of-year seasonality
    doy = df.index.dayofyear.values
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    # month sin/cos (optional but helpful)
    m = df.index.month.values
    df["month_sin"] = np.sin(2 * np.pi * m / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * m / 12.0)
    return df

def add_lag_rolling_features(df: pd.DataFrame, rain_threshold_mm: float) -> pd.DataFrame:
    out = df.copy()

    # binary target for the SAME day
    out["rain_today"] = (out[TARGET_DAILY] >= rain_threshold_mm).astype(int)

    # lags 1..7 for precipitation and key variables
    lag_vars = ["PRECTOTCORR","T2M","T2M_MAX","T2M_MIN","RH2M","T2MDEW","ALLSKY_SFC_SW_DWN","EVPTRNS","WS2M"]
    for col in lag_vars:
        for L in range(1, 8):
            out[f"{col}_lag{L}"] = out[col].shift(L)

    # simple rolling windows (3 and 7 days) on precip
    for win in [3, 7]:
        out[f"PRECTOTCORR_rollsum_{win}"] = out["PRECTOTCORR"].shift(1).rolling(win).sum()
        out[f"PRECTOTCORR_rollmean_{win}"] = out["PRECTOTCORR"].shift(1).rolling(win).mean()

    return out

def build_xy(df_feat: pd.DataFrame):
    # input X is all feature cols except target
    y = df_feat["rain_today"]
    X = df_feat.drop(columns=["rain_today"])
    # drop rows with any NA (due to lags/rollings)
    mask = X.notna().all(axis=1)
    X = X.loc[mask]
    y = y.loc[mask]
    return X, y

def time_split_train_test(X: pd.DataFrame, y: pd.Series, test_days: int) -> tuple:
    if len(X) <= test_days:
        raise ValueError("Not enough rows to keep test_days. Provide more daily data.")
    X_train, X_test = X.iloc[:-test_days].copy(), X.iloc[-test_days:].copy()
    y_train, y_test = y.iloc[:-test_days].copy(), y.iloc[-test_days:].copy()
    return X_train, X_test, y_train, y_test

def build_pipeline(class_weight="balanced"):
    base = LinearSVC(random_state=42, dual=False, class_weight=class_weight, max_iter=50000)
    pipe = Pipeline([("scaler", StandardScaler(with_mean=True, with_std=True)), ("clf", base)])
    return pipe

def tune_and_fit(pipe, X_train, y_train, calibrate: bool):
    params = {
        "clf__C": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
    }
    tscv = TimeSeriesSplit(n_splits=5)
    search = GridSearchCV(pipe, param_grid=params, cv=tscv, scoring="f1", n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    if calibrate:
        best = CalibratedClassifierCV(best, cv=5, method="sigmoid")
        best.fit(X_train, y_train)
    return best

def evaluate(model, X_train, y_train, X_test, y_test, calibrated: bool):
    if calibrated and hasattr(model, "predict_proba"):
        p_te = model.predict_proba(X_test)[:,1]
        yhat_te = (p_te >= 0.5).astype(int)
        try:
            auc = roc_auc_score(y_test, p_te)
        except Exception:
            auc = float("nan")
    else:
        s_te = model.decision_function(X_test)
        yhat_te = (s_te >= 0.0).astype(int)
        try:
            auc = roc_auc_score(y_test, s_te)
        except Exception:
            auc = float("nan")

    metrics = {
        "test_acc": accuracy_score(y_test, yhat_te),
        "test_precision": precision_score(y_test, yhat_te, zero_division=0),
        "test_recall": recall_score(y_test, yhat_te, zero_division=0),
        "test_f1": f1_score(y_test, yhat_te, zero_division=0),
        "test_auc": auc,
    }
    return metrics, yhat_te

def main():
    ap = argparse.ArgumentParser(description="Train DAILY LinearSVC to classify rain (yes/no)")
    ap.add_argument("--csv", type=str, required=True, help="Daily CSV path")
    ap.add_argument("--out", type=str, default="./outputs_daily_cls")
    ap.add_argument("--window_years", type=int, default=5)
    ap.add_argument("--test_days", type=int, default=60)
    ap.add_argument("--rain_threshold_mm", type=float, default=1.0)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--tag", type=str, default="dataset")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = read_daily_csv(args.csv)
    df_full_min, df_full_max = df.index.min().date(), df.index.max().date()
    df = last_n_years_daily(df, args.window_years)
    print(f"Range in CSV (full): {df_full_min} → {df_full_max}")
    print(f"Range after {args.window_years}y slice: {df.index.min().date()} → {df.index.max().date()}")
    print(f"Rows after slice: {len(df)}")

    df = add_seasonality(df)
    df_feat = add_lag_rolling_features(df, args.rain_threshold_mm)
    X, y = build_xy(df_feat)

    X_train, X_test, y_train, y_test = time_split_train_test(X, y, test_days=args.test_days)

    pipe = build_pipeline(class_weight="balanced")
    model = tune_and_fit(pipe, X_train, y_train, calibrate=args.calibrate)

    metrics, yhat_te = evaluate(model, X_train, y_train, X_test, y_test, calibrated=args.calibrate)

    # Save
    joblib.dump(model, out_dir / f"{args.tag}_daily_linear_svc.joblib")
    with open(out_dir / f"{args.tag}_daily_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    pd.DataFrame(confusion_matrix(y_test, yhat_te), index=["true_0","true_1"], columns=["pred_0","pred_1"]).to_csv(out_dir / f"{args.tag}_daily_confusion_matrix.csv")
    pd.DataFrame({
        "date": X_test.index,
        "y_true_rain": y_test.values,
        "y_pred": yhat_te
    }).to_csv(out_dir / f"{args.tag}_daily_test_predictions.csv", index=False)

    print("Metrics:")
    for k,v in metrics.items():
        try:
            print(f"  {k}: {v:.4f}")
        except Exception:
            print(f"  {k}: {v}")
    print(f"Artifacts saved to: {out_dir.resolve()}")

if __name__ == "__main__":
    main()
