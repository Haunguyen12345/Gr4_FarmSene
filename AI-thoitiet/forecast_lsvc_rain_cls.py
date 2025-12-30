#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Forecast next-month rain (yes/no) using a trained LinearSVC (optionally calibrated).
- Must mirror the same feature engineering as in training.
Usage:
  python forecast_lsvc_rain_cls.py --csv "Mekong_Agri_CSV/CaMau_Full_Agri_2015_2024.csv" \
    --model "./outputs_cls/dataset1_linear_svc.joblib" --rain_threshold_mm 1.0 --calibrated
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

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
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.sort_values(DATE_COL).set_index(DATE_COL)
    return df

def daily_to_monthly(df: pd.DataFrame) -> pd.DataFrame:
    agg = {col: "mean" for col in FEATURE_COLS}
    agg[TARGET_DAILY] = "sum"
    return df[FEATURE_COLS].resample("MS").agg(agg)

def build_features(monthly: pd.DataFrame) -> pd.DataFrame:
    for lag in [1,2,3]:
        monthly[f"PRECTOTCORR_lag{lag}"] = monthly[TARGET_DAILY].shift(lag)
    monthly["PRECTOTCORR_lag12"] = monthly[TARGET_DAILY].shift(12)
    for col in ["T2M","T2M_MAX","T2M_MIN","RH2M","T2MDEW","GWETTOP","GWETROOT","TS","ALLSKY_SFC_SW_DWN","EVPTRNS","WS2M","WD2M"]:
        monthly[f"{col}_lag1"] = monthly[col].shift(1)
    seas = month_sin_cos(monthly.index)
    X = pd.concat([monthly, seas], axis=1)
    X = X.dropna()  # drop rows that can't form full features
    return X

def main():
    ap = argparse.ArgumentParser(description="Forecast next-month rain (yes/no) using a trained LinearSVC")
    ap.add_argument("--csv", required=True, type=str)
    ap.add_argument("--model", required=True, type=str)
    ap.add_argument("--rain_threshold_mm", type=float, default=1.0, help="Same threshold used in training")
    ap.add_argument("--out", type=str, default="./outputs_cls")
    ap.add_argument("--calibrated", action="store_true", help="Set this if the model was calibrated")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = safe_read_csv(args.csv)
    monthly = daily_to_monthly(df)
    X_all = build_features(monthly)
    x_last = X_all.iloc[[-1]].copy()
    last_month = x_last.index[-1]
    next_month = (last_month + pd.offsets.MonthBegin(1))

    model = joblib.load(args.model)
    if args.calibrated and hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(x_last)[:,1][0])
        pred = int(prob >= 0.5)
        score_str = f"prob_rain={prob:.3f} (thr=0.5)"
    else:
        score = float(model.decision_function(x_last)[0])
        pred = int(score >= 0.0)
        score_str = f"decision_function={score:.3f} (thr=0.0)"

    out_csv = out_dir / ("next_month_rain_cls_" + Path(args.model).stem + ".csv")
    pd.DataFrame({
        "forecast_month": [next_month.date()],
        "rain_label(1=yes)": [pred],
        "note": [score_str]
    }).to_csv(out_csv, index=False)

    print(f"Last feature month: {last_month.date()} -> Forecast for next month {next_month.date()} = {pred} (1=rain). {score_str}")
    print(f"Saved to: {out_csv.resolve()}")

if __name__ == "__main__":
    main()
