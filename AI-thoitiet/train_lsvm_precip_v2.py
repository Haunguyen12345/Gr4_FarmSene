#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Improved LinearSVR training for next-month precipitation (PRECTOTCORR) with stability fixes:
- Aggregates daily -> monthly (sum precip, mean others)
- Adds month seasonality (sin/cos), lags 1..3 and lag12 for precip, lag1 for covariates
- Robust metrics: MAE/RMSE/R2 + sMAPE; MAPE computed only when y_true >= 5 mm
- Non-negative predictions (clip >= 0)
- Wider hyperparameter search incl. dual=False and higher max_iter
- Optional --log1p target transform to stabilize skew (strongly recommended if many zeros)
- NEW: --window_years (default 5) to control training window length
"""

import json
import math
import argparse
from pathlib import Path
from typing import Tuple, Dict

import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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
    # encoding='utf-8-sig' để phòng BOM
    df = pd.read_csv(path, encoding="utf-8-sig")
    if DATE_COL not in df.columns:
        raise ValueError(f"Missing column '{DATE_COL}' in {path}")
    for c in FEATURE_COLS:
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}' in {path}")
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.sort_values(DATE_COL).set_index(DATE_COL)
    return df

def last_n_years(df: pd.DataFrame, n_years: int) -> pd.DataFrame:
    if len(df) == 0:
        return df
    end = df.index.max()
    start = end - pd.DateOffset(years=n_years)
    return df.loc[df.index > start]

def daily_to_monthly(df: pd.DataFrame) -> pd.DataFrame:
    agg = {col: "mean" for col in FEATURE_COLS}
    agg[TARGET_DAILY] = "sum"
    monthly = df[FEATURE_COLS].resample("MS").agg(agg)
    return monthly

def build_supervised(monthly: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    # seasonal features
    seas = month_sin_cos(monthly.index)

    # precip lags
    for lag in [1, 2, 3]:
        monthly[f"PRECTOTCORR_lag{lag}"] = monthly[TARGET_DAILY].shift(lag)
    # seasonal lag 12
    monthly["PRECTOTCORR_lag12"] = monthly[TARGET_DAILY].shift(12)

    # 1-month lag for other covariates
    cov_lag1 = [
        "T2M","T2M_MAX","T2M_MIN","RH2M","T2MDEW","GWETTOP",
        "GWETROOT","TS","ALLSKY_SFC_SW_DWN","EVPTRNS","WS2M","WD2M"
    ]
    for col in cov_lag1:
        monthly[f"{col}_lag1"] = monthly[col].shift(1)

    X = pd.concat([monthly, seas], axis=1)
    y = monthly[TARGET_DAILY].shift(-1)  # next-month precipitation

    df_super = X.copy()
    df_super["y"] = y
    df_super = df_super.dropna()
    y = df_super.pop("y")
    X = df_super
    return X, y

def time_split_train_test(X: pd.DataFrame, y: pd.Series, test_months: int = 12):
    if len(X) <= test_months:
        raise ValueError("Not enough data to keep 12 months for test. Provide > 24 monthly rows.")
    X_train, X_test = X.iloc[:-test_months].copy(), X.iloc[-test_months:].copy()
    y_train, y_test = y.iloc[:-test_months].copy(), y.iloc[-test_months:].copy()
    return X_train, X_test, y_train, y_test

def build_pipeline() -> Pipeline:
    pre = StandardScaler(with_mean=True, with_std=True)
    model = LinearSVR(random_state=42, loss="squared_epsilon_insensitive")
    return Pipeline([("scaler", pre), ("model", model)])

def tune_and_fit(pipe: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    params = {
        "model__epsilon": [0.0, 0.1, 0.2, 0.5, 1.0],
        "model__C": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
        "model__max_iter": [10000, 50000, 100000],
        "model__dual": [False, True],
    }
    tscv = TimeSeriesSplit(n_splits=5)
    search = RandomizedSearchCV(
        pipe,
        param_distributions=params,
        n_iter=40,
        cv=tscv,
        scoring="neg_mean_absolute_error",
        random_state=42,
        verbose=0,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_

def _compute_metrics(y_true, y_pred):
    # clip non-negative
    y_pred = np.clip(y_pred, 0.0, None)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    # robust MAPE: only where y_true >= 5mm
    mask = np.abs(y_true) >= 5.0
    if np.any(mask):
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / np.abs(y_true[mask]))) * 100)
    else:
        mape = float("nan")

    # sMAPE
    denom = (np.abs(y_true) + np.abs(y_pred))
    smape = float(100.0 * np.mean(np.where(denom > 1e-9, np.abs(y_pred - y_true) / denom, 0.0)))
    return mae, rmse, mape, r2, smape

def evaluate(model: Pipeline, X_train, y_train, X_test, y_test) -> Dict[str, float]:
    yhat_tr = model.predict(X_train)
    yhat_te = model.predict(X_test)
    mae_tr, rmse_tr, mape_tr, r2_tr, smape_tr = _compute_metrics(y_train.values, yhat_tr)
    mae_te, rmse_te, mape_te, r2_te, smape_te = _compute_metrics(y_test.values, yhat_te)
    return {
        "train_mae": mae_tr, "train_rmse": rmse_tr, "train_mape%": mape_tr, "train_smape%": smape_tr, "train_r2": r2_tr,
        "test_mae": mae_te, "test_rmse": rmse_te, "test_mape%": mape_te, "test_smape%": smape_te, "test_r2": r2_te,
    }

def save_artifacts(tag: str, model: Pipeline, X_train: pd.DataFrame, metrics: Dict[str, float],
                   X_test: pd.DataFrame, y_test: pd.Series, out_dir: Path):
    model_path = out_dir / f"{tag}_linear_svm.joblib"
    joblib.dump(model, model_path)

    # coefficients
    try:
        coef = model.named_steps["model"].coef_.ravel()
        feature_names = X_train.columns.tolist()
        coef_df = pd.DataFrame({"feature": feature_names, "coef": coef}).sort_values("coef", ascending=False)
        coef_df.to_csv(out_dir / f"{tag}_coef.csv", index=False)
    except Exception as e:
        with open(out_dir / f"{tag}_coef_error.txt", "w", encoding="utf-8") as f:
            f.write(str(e))

    preds = model.predict(X_test)
    preds = np.clip(preds, 0.0, None)
    pred_df = pd.DataFrame({"month": X_test.index, "y_true_next_month_precip": y_test.values, "y_pred": preds})
    pred_df.to_csv(out_dir / f"{tag}_predictions.csv", index=False)

    with open(out_dir / f"{tag}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

def main():
    parser = argparse.ArgumentParser(description="Train improved LinearSVR for next-month precipitation.")
    # ✅ Dùng forward slash để tránh lỗi escape
    parser.add_argument("--csv1", type=str, default="Mekong_Agri_CSV/CaMau_Full_Agri_2015_2024.csv", help="Path to dataset 1 CSV")
    parser.add_argument("--csv2", type=str, default="Mekong_Agri_CSV/CanTho_Full_Agri_2015_2024.csv", help="Path to dataset 2 CSV")
    parser.add_argument("--out", type=str, default="./outputs", help="Output directory")
    parser.add_argument("--test_months", type=int, default=12, help="Size of test set in months")
    parser.add_argument("--log1p", action="store_true", help="Use log1p target transform during training (recommended)")
    parser.add_argument("--window_years", type=int, default=5, help="How many latest years to keep for training (default: 5)")
    args = parser.parse_args()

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
        X, y = build_supervised(monthly)
        print(f"Monthly rows after features: {len(X)}")

        # optional log1p transform
        X_train, X_test, y_train, y_test = time_split_train_test(X, y, test_months=args.test_months)
        y_train_trf = np.log1p(np.clip(y_train.values, 0.0, None)) if args.log1p else y_train.values
        y_test_orig = y_test.values  # keep original for metrics later

        pipe = build_pipeline()
        best_model = tune_and_fit(pipe, X_train, y_train_trf)

        # predictions in original scale for metrics
        yhat_tr = best_model.predict(X_train)
        yhat_te = best_model.predict(X_test)
        if args.log1p:
            yhat_tr = np.expm1(yhat_tr)
            yhat_te = np.expm1(yhat_te)

        # compute metrics using original scale
        mae_tr, rmse_tr, mape_tr, r2_tr, smape_tr = _compute_metrics(y_train.values, yhat_tr)
        mae_te, rmse_te, mape_te, r2_te, smape_te = _compute_metrics(y_test_orig, yhat_te)
        metrics = {
            "train_mae": mae_tr, "train_rmse": rmse_tr, "train_mape%": mape_tr, "train_smape%": smape_tr, "train_r2": r2_tr,
            "test_mae": mae_te, "test_rmse": rmse_te, "test_mape%": mape_te, "test_smape%": smape_te, "test_r2": r2_te,
        }

        print("Metrics:")
        for k, v in metrics.items():
            try:
                print(f"  {k}: {v:.4f}")
            except Exception:
                print(f"  {k}: {v}")

        save_artifacts(tag, best_model, X_train, metrics, X_test, y_test, out_dir)
        print(f"Artifacts saved to: {out_dir.resolve()}")

    run_one(args.csv1, tag="dataset1")
    run_one(args.csv2, tag="dataset2")

if __name__ == "__main__":
    main()
