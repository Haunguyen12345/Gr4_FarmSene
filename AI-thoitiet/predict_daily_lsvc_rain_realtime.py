#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real-time prediction using today's weather input + history from CSV, with a trained LinearSVC.
Requires the feature name list exported by export_daily_feature_names.py to ensure exact alignment.

Usage example:
  python predict_daily_lsvc_rain_realtime.py \
    --csv "Mekong_Agri_CSV/CanTho_Full_Agri_2015_2024.csv" \
    --model "./outputs_daily_cls/cantho_daily_linear_svc.joblib" \
    --features "./outputs_daily_cls/cantho_daily_feature_names.txt" \
    --date "2024-12-01" \
    --T2M 26.3 --T2M_MAX 31.0 --T2M_MIN 22.0 --RH2M 78.0 --T2MDEW 22.5 \
    --GWETTOP 0.58 --GWETROOT 0.60 --TS 26.9 --ALLSKY_SFC_SW_DWN 16.0 \
    --EVPTRNS 1.30 --WS2M 1.5 --WD2M 100.0 \
    --calibrated --out "./outputs_daily_cls"

Notes:
- PRECTOTCORR for "today" is UNKNOWN and will NOT be used (only its lags/rollings are used).
- History (lags 1..7) is built from the CSV up to the day BEFORE the requested date.
- If you omit --date, the script uses the last date in CSV + treats your inputs as that day's features.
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

def build_features_with_today(history_df: pd.DataFrame, today_row: pd.Series, target_date: pd.Timestamp) -> pd.DataFrame:
    # Combine history up to yesterday + today's row
    if target_date in history_df.index:
        # replace if exists
        history_df = history_df.drop(index=target_date)
    df_all = pd.concat([history_df, today_row.to_frame().T])
    df_all = df_all.sort_index()

    # Add seasonality & lags
    df_all = add_seasonality(df_all)
    df_all = add_lag_rolling_features(df_all)

    # Drop the label if present; we don't know today's precipitation
    if "rain_today" in df_all.columns:
        df_all = df_all.drop(columns=["rain_today"])

    # Keep the row of the target date only
    return df_all.loc[[target_date]]

def main():
    ap = argparse.ArgumentParser(description="Real-time daily rain prediction with today's inputs")
    ap.add_argument("--csv", required=True, type=str, help="Historical daily CSV (for lags)")
    ap.add_argument("--model", required=True, type=str, help="Trained model path (.joblib)")
    ap.add_argument("--features", required=True, type=str, help="Feature name list exported by export_daily_feature_names.py")
    ap.add_argument("--date", type=str, default=None, help='Target date YYYY-MM-DD; if omitted, uses last date in CSV')
    ap.add_argument("--out", type=str, default="./outputs_daily_cls")
    ap.add_argument("--calibrated", action="store_true")

    # Today's inputs (all optional but recommended)
    for col in ["T2M","T2M_MAX","T2M_MIN","RH2M","T2MDEW","GWETTOP","GWETROOT","TS","ALLSKY_SFC_SW_DWN","EVPTRNS","WS2M","WD2M"]:
        ap.add_argument(f"--{col}", type=float, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load history
    hist = read_daily_csv(args.csv)

    # Determine target date
    if args.date is None:
        target_date = hist.index.max()
    else:
        target_date = pd.to_datetime(args.date)

    # 2) Build today's row from inputs
    today_vals = {}
    for col in ["T2M","T2M_MAX","T2M_MIN","RH2M","T2MDEW","GWETTOP","GWETROOT","TS","ALLSKY_SFC_SW_DWN","EVPTRNS","WS2M","WD2M"]:
        today_vals[col] = getattr(args, col)
        if today_vals[col] is None:
            # fallback to historical value on that date if available; else use previous day's value
            if target_date in hist.index and col in hist.columns and pd.notna(hist.loc[target_date, col]):
                today_vals[col] = float(hist.loc[target_date, col])
            else:
                prev = hist.loc[:target_date].iloc[-1] if target_date >= hist.index.min() else None
                today_vals[col] = float(prev[col]) if prev is not None and col in prev.index and pd.notna(prev[col]) else 0.0

    # PRECTOTCORR (today) is unknown -> set to 0.0 placeholder (lags use history only)
    today_vals["PRECTOTCORR"] = 0.0

    today_row = pd.Series(today_vals, name=target_date)

    # 3) Use history up to yesterday for lags
    history_upto_yday = hist.loc[hist.index < target_date].copy()

    # 4) Build feature row for the target date
    X_today = build_features_with_today(history_upto_yday, today_row, target_date)

    # 5) Align with training feature names (order & missing columns)
    feat_list = Path(args.features).read_text(encoding="utf-8").splitlines()
    for c in feat_list:
        if c not in X_today.columns:
            X_today[c] = 0.0
    X_today = X_today[feat_list]

    # 6) Predict
    model = joblib.load(args.model)
    if args.calibrated and hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(X_today)[:,1][0])
        pred = int(prob >= 0.5)
        note = f"prob_rain={prob:.3f} (thr=0.5)"
    else:
        score = float(model.decision_function(X_today)[0])
        pred = int(score >= 0.0)
        note = f"decision_function={score:.3f} (thr=0.0)"

    out_csv = out_dir / f"realtime_daily_{Path(args.model).stem}.csv"
    pd.DataFrame({"date":[target_date.date()], "rain_label(1=yes)":[pred], "note":[note]}).to_csv(out_csv, index=False)

    print(f"Real-time prediction for {target_date.date()}: {pred} (1=rain). {note}")
    print(f"Saved to: {out_csv.resolve()}")

if __name__ == "__main__":
    main()
