#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from flask import Flask, render_template, request
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

# ================== CONFIG (edit to your paths) ==================
CSV_PATHS = {
    "cantho": "Mekong_Agri_CSV/CanTho_Full_Agri_2015_2024.csv",
    "camau":  "Mekong_Agri_CSV/CaMau_Full_Agri_2015_2024.csv",
}

MODEL_PATHS = {
    "cantho": "./outputs_daily_cls/cantho_daily_linear_svc.joblib",
    "camau":  "./outputs_daily_cls/camau_daily_linear_svc.joblib",
}
FEATURE_LISTS = {
    "cantho": "./outputs_daily_cls/cantho_daily_feature_names.txt",
    "camau":  "./outputs_daily_cls/camau_daily_feature_names.txt",
}

MONTHLY_MODEL_PATHS = {
    "cantho": "./outputs/dataset2_linear_svm.joblib",
    "camau":  "./outputs/dataset1_linear_svm.joblib",
}

DATE_COL = "Date"
TARGET_DAILY = "PRECTOTCORR"
BASE_FEATURES = [
    "T2M","T2M_MAX","T2M_MIN","RH2M","T2MDEW","GWETTOP","GWETROOT",
    "TS","ALLSKY_SFC_SW_DWN","EVPTRNS","WS2M","WD2M"
]

def read_daily_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.sort_values(DATE_COL).set_index(DATE_COL)
    return df

def add_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    doy = out.index.dayofyear.values
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    m = out.index.month.values
    out["month_sin"] = np.sin(2 * np.pi * m / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * m / 12.0)
    return out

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
    hist = history_df.copy()
    if target_date in hist.index:
        hist = hist.drop(index=target_date)
    df_all = pd.concat([hist, today_row.to_frame().T]).sort_index()
    df_all = add_seasonality(df_all)
    df_all = add_lag_rolling_features(df_all)
    return df_all.loc[[target_date]]

def ensure_feature_order(X_today: pd.DataFrame, feat_list_path: str) -> pd.DataFrame:
    feats = Path(feat_list_path).read_text(encoding="utf-8").splitlines()
    for c in feats:
        if c not in X_today.columns:
            X_today[c] = 0.0
    return X_today[feats]

def daily_to_monthly(df: pd.DataFrame) -> pd.DataFrame:
    agg = {col: "mean" for col in BASE_FEATURES}
    agg[TARGET_DAILY] = "sum"
    return df[[*BASE_FEATURES, TARGET_DAILY]].resample("MS").agg(agg)

def month_sin_cos(idx: pd.DatetimeIndex) -> pd.DataFrame:
    m = idx.month.values
    sin = np.sin(2 * np.pi * m / 12)
    cos = np.cos(2 * np.pi * m / 12)
    return pd.DataFrame({"month_sin": sin, "month_cos": cos}, index=idx)

def build_monthly_supervised(monthly: pd.DataFrame):
    X = monthly.copy()
    seas = month_sin_cos(X.index)
    for lag in [1,2,3]:
        X[f"PRECTOTCORR_lag{lag}"] = X[TARGET_DAILY].shift(lag)
    X["PRECTOTCORR_lag12"] = X[TARGET_DAILY].shift(12)
    for col in ["T2M","T2M_MAX","T2M_MIN","RH2M","T2MDEW","GWETTOP","GWETROOT","TS","ALLSKY_SFC_SW_DWN","EVPTRNS","WS2M","WD2M"]:
        X[f"{col}_lag1"] = X[col].shift(1)
    X = pd.concat([X, seas], axis=1)
    y_next = X[TARGET_DAILY].shift(-1)
    df = X.copy()
    df["y"] = y_next
    df = df.dropna()
    y = df.pop("y")
    return df, y

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    three_day = None
    monthly_fc = None
    error = None

    # Default selection
    location = request.form.get("location", "cantho")
    model_path = MODEL_PATHS.get(location, "")
    csv_path = CSV_PATHS.get(location, "")
    feat_path = FEATURE_LISTS.get(location, "")
    monthly_model_path = MONTHLY_MODEL_PATHS.get(location, "")

    # Default date
    date_str = request.form.get("date", "")

    # Keep form values
    thr_str = request.form.get("thr", "0.50")
    try:
        prob_thr = max(0.0, min(1.0, float(thr_str)))
    except Exception:
        prob_thr = 0.50
    form_values = {"location": location, "date": date_str, "thr": f"{prob_thr:.2f}"}
    for col in BASE_FEATURES:
        form_values[col] = request.form.get(col, "")

    used_values = None  # values actually used for forecasting
    used_flags = None   # whether each field was user-input or auto-filled

    if request.method == "POST":
        try:
            # Load history
            hist = read_daily_csv(csv_path)
            target_date = pd.to_datetime(date_str) if date_str else hist.index.max()

            # Build today's value dict (fill blanks from CSV/yesterday)
            today_vals = {}
            used_flags = {}
            for col in BASE_FEATURES:
                val_str = form_values[col]
                if val_str not in ("", None):
                    try:
                        today_vals[col] = float(val_str)
                        used_flags[col] = "user"
                    except Exception:
                        today_vals[col] = 0.0
                        used_flags[col] = "invalid"
                else:
                    if target_date in hist.index and col in hist.columns and pd.notna(hist.loc[target_date, col]):
                        today_vals[col] = float(hist.loc[target_date, col])
                        used_flags[col] = "csv"
                    else:
                        prev = hist.loc[:target_date].iloc[-1]
                        today_vals[col] = float(prev[col]) if col in prev.index and pd.notna(prev[col]) else 0.0
                        used_flags[col] = "yesterday"
            # precipitation today unknown
            today_vals["PRECTOTCORR"] = 0.0

            # expose used_values back to UI
            used_values = {k: today_vals[k] for k in BASE_FEATURES}

            today_row = pd.Series(today_vals, name=target_date)
            history_upto_yday = hist.loc[hist.index < target_date].copy()

            # Build features
            X_today = build_features_with_today(history_upto_yday, today_row, target_date)
            X_today = ensure_feature_order(X_today, feat_path)

            # Predict daily
            model = joblib.load(model_path)
            if hasattr(model, "predict_proba"):
                prob = float(model.predict_proba(X_today)[:,1][0])
                pred = int(prob >= prob_thr)
                note = f"Xác suất mưa = {prob*100:.1f}% (ngưỡng {prob_thr*100:.0f}%)"
            else:
                score = float(model.decision_function(X_today)[0])
                pred = int(score >= 0.0)
                note = f"Điểm quyết định = {score:.3f} (ngưỡng 0.0)"

            # export debug feature row for verification
            debug_dir = Path("./outputs_daily_cls")
            debug_dir.mkdir(parents=True, exist_ok=True)
            debug_path = debug_dir / f"debug_features_{location}_{target_date.strftime('%Y%m%d')}.csv"
            X_today.assign(**{"__source_"+k: used_flags[k] for k in used_flags}).to_csv(debug_path, index=True)
            result = {
                "date": target_date.strftime("%Y-%m-%d"),
                "location": location,
                "pred_label": pred,
                "note": note
            }

            # 3-day ahead (persistence of today's covariates)
            three_day = []
            for k in [1,2,3]:
                d = target_date + pd.Timedelta(days=k)
                fwd_vals = today_vals.copy()
                row = pd.Series(fwd_vals, name=d)
                hist_upto = pd.concat([hist, pd.DataFrame([today_vals], index=[target_date])])
                hist_upto = hist_upto.loc[hist_upto.index < d]
                X_d = build_features_with_today(hist_upto, row, d)
                X_d = ensure_feature_order(X_d, feat_path)
                if hasattr(model, "predict_proba"):
                    p = float(model.predict_proba(X_d)[:,1][0])
                    yhat = int(p >= prob_thr)
                    note_d = f"{p*100:.1f}%"
                else:
                    s = float(model.decision_function(X_d)[0])
                    yhat = int(s >= 0.0)
                    note_d = f"score={s:.3f}"
                three_day.append({"date": d.strftime("%Y-%m-%d"), "label": yhat, "note": note_d, "vals": fwd_vals})

            # Monthly (optional)
            try:
                monthly_model_file = Path(monthly_model_path)
                if monthly_model_file.exists():
                    hist_wo_today = hist.loc[hist.index < target_date].copy()
                    monthly = daily_to_monthly(hist_wo_today)
                    Xm, ym = build_monthly_supervised(monthly)
                    X_last = Xm.iloc[[-1]]
                    m_model = joblib.load(monthly_model_file)
                    yhat_m = float(m_model.predict(X_last)[0])
                    yhat_m = max(0.0, yhat_m)
                    last_month = X_last.index[-1]
                    next_month = (last_month + pd.offsets.MonthBegin(1)).strftime("%Y-%m")
                    monthly_fc = {"month": next_month, "precip_mm": round(yhat_m, 2)}
                else:
                    monthly_fc = {"info": "Không có mô hình tháng. Huấn luyện để bật tính năng này."}
            except Exception as e:
                monthly_fc = {"error": str(e)}

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        result=result,
        three_day=three_day,
        monthly_fc=monthly_fc,
        error=error,
        csv_paths=CSV_PATHS,
        model_paths=MODEL_PATHS,
        feature_paths=FEATURE_LISTS,
        form_values=form_values,
        used_values=used_values,
        used_flags=used_flags,
        prob_thr=prob_thr
    )

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
