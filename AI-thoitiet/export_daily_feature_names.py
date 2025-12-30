#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export the exact DAILY feature names used for training, without retraining.
This mirrors train_daily_lsvc_rain.py feature engineering and saves the column list.
Usage:
  python export_daily_feature_names.py --csv "Mekong_Agri_CSV/CanTho_Full_Agri_2015_2024.csv" \
    --out "./outputs_daily_cls" --window_years 5 --rain_threshold_mm 1.0 --tag "cantho"
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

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

def last_n_years_daily(df: pd.DataFrame, n_years: int) -> pd.DataFrame:
    if df.empty: return df
    end = df.index.max()
    start = end - pd.DateOffset(years=n_years)
    return df.loc[df.index > start]

def add_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    doy = df.index.dayofyear.values
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    m = df.index.month.values
    df["month_sin"] = np.sin(2 * np.pi * m / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * m / 12.0)
    return df

def add_lag_rolling_features(df: pd.DataFrame, rain_threshold_mm: float) -> pd.DataFrame:
    out = df.copy()
    out["rain_today"] = (out[TARGET_DAILY] >= rain_threshold_mm).astype(int)
    lag_vars = ["PRECTOTCORR","T2M","T2M_MAX","T2M_MIN","RH2M","T2MDEW","ALLSKY_SFC_SW_DWN","EVPTRNS","WS2M"]
    for col in lag_vars:
        for L in range(1, 8):
            out[f"{col}_lag{L}"] = out[col].shift(L)
    for win in [3, 7]:
        out[f"PRECTOTCORR_rollsum_{win}"] = out["PRECTOTCORR"].shift(1).rolling(win).sum()
        out[f"PRECTOTCORR_rollmean_{win}"] = out["PRECTOTCORR"].shift(1).rolling(win).mean()
    return out

def build_xy(df_feat: pd.DataFrame):
    y = df_feat["rain_today"]
    X = df_feat.drop(columns=["rain_today"])
    mask = X.notna().all(axis=1)
    X = X.loc[mask]
    y = y.loc[mask]
    return X, y

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=str)
    ap.add_argument("--out", default="./outputs_daily_cls", type=str)
    ap.add_argument("--window_years", default=5, type=int)
    ap.add_argument("--rain_threshold_mm", default=1.0, type=float)
    ap.add_argument("--tag", default="dataset", type=str)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = read_daily_csv(args.csv)
    df = last_n_years_daily(df, args.window_years)
    df = add_seasonality(df)
    df_feat = add_lag_rolling_features(df, args.rain_threshold_mm)
    X, y = build_xy(df_feat)

    # Save feature names in order
    feats = list(X.columns)
    (out_dir / f"{args.tag}_daily_feature_names.txt").write_text("\n".join(feats), encoding="utf-8")
    print(f"Saved feature names: {(out_dir / f'{args.tag}_daily_feature_names.txt').resolve()}")
    print(f"Total features: {len(feats)}")

if __name__ == "__main__":
    main()
