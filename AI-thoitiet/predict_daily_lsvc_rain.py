#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real-time DAILY prediction: given a specific DATE (or default = last date in CSV),
predict whether that day will have rain (yes/no) using a trained LinearSVC model.
- Mirrors the daily feature engineering used in training.
Usage examples:
  python predict_daily_lsvc_rain.py --csv "Mekong_Agri_CSV/CaMau_Full_Agri_2015_2024.csv" \
    --model "./outputs_daily_cls/camau_daily_linear_svc.joblib" --date "2024-12-01" --calibrated
  # If --date is omitted, uses the last available day in CSV.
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

def read_daily_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.sort_values(DATE_COL).set_index(DATE_COL)
    return df

def add_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    doy = df.index.dayofyear.values
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    m = df.index.month.values
    df["month_sin"] = np.sin(2 * np.pi * m / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * m / 12.0)
    return df

def add_lag_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    lag_vars = ["PRECTOTCORR","T2M","T2M_MAX","T2M_MIN","RH2M","T2MDEW","ALLSKY_SFC_SW_DWN","EVPTRNS","WS2M"]
    for col in lag_vars:
        for L in range(1, 8):
            out[f"{col}_lag{L}"] = out[col].shift(L)
    for win in [3, 7]:
        out[f"PRECTOTCORR_rollsum_{win}"] = out["PRECTOTCORR"].shift(1).rolling(win).sum()
        out[f"PRECTOTCORR_rollmean_{win}"] = out["PRECTOTCORR"].shift(1).rolling(win).mean()
    return out

def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    df = add_seasonality(df)
    df = add_lag_rolling_features(df)
    # drop rows with NaNs introduced by lags
    return df.dropna()

def main():
    ap = argparse.ArgumentParser(description="Predict daily rain (yes/no) for a given date using a trained LinearSVC")
    ap.add_argument("--csv", type=str, required=True, help="Daily CSV path")
    ap.add_argument("--model", type=str, required=True, help="Trained model path")
    ap.add_argument("--date", type=str, default=None, help='Date to predict, e.g., "2024-12-01". If omitted, uses last date in CSV')
    ap.add_argument("--calibrated", action="store_true", help="Set this if the model was calibrated")
    ap.add_argument("--out", type=str, default="./outputs_daily_cls")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_raw = read_daily_csv(args.csv)
    df_feat = build_feature_matrix(df_raw)

    if args.date is None:
        target_date = df_raw.index.max().date()
    else:
        target_date = pd.to_datetime(args.date).date()

    if target_date not in df_feat.index.date:
        # Find closest previous date with full features (since lags need previous days)
        avail_dates = pd.to_datetime(df_feat.index.date)
        candidates = df_feat.index[df_feat.index.date <= target_date]
        if len(candidates) == 0:
            raise ValueError("Not enough history before the requested date to build lag features.")
        x_date = candidates.max()
    else:
        x_date = pd.to_datetime(target_date)

    x = df_feat.loc[[x_date]].copy()

    model = joblib.load(args.model)
    if args.calibrated and hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(x)[:,1][0])
        pred = int(prob >= 0.5)
        note = f"prob_rain={prob:.3f} (thr=0.5)"
    else:
        score = float(model.decision_function(x)[0])
        pred = int(score >= 0.0)
        note = f"decision_function={score:.3f} (thr=0.0)"

    out_csv = out_dir / f"predict_daily_{Path(args.model).stem}.csv"
    pd.DataFrame({
        "date": [x_date.date()],
        "rain_label(1=yes)": [pred],
        "note": [note]
    }).to_csv(out_csv, index=False)

    print(f"Prediction for {x_date.date()}: {pred} (1=rain). {note}")
    print(f"Saved to: {out_csv.resolve()}")

if __name__ == "__main__":
    main()
