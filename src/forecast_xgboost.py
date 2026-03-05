# src/forecast_xgboost.py
import pandas as pd
import numpy as np

def _time_features_for_date(dt: pd.Timestamp):
    return {
        "year": dt.year,
        "month": dt.month,
        "weekofyear": int(dt.isocalendar().week),
    }

def forecast_next_weeks_xgb(
    ts: pd.DataFrame,
    store_id: int,
    model_bundle: dict,
    weeks: int = 12,
    lags=(1, 2, 4, 8, 12),
    rolls=(4, 8, 12),
):
    """
    Recursive multi-step forecast for XGBoost using lag/rolling features.
    Uses last known/predicted sales to generate future features.
    """
    model = model_bundle["model"]
    feature_names = model_bundle["feature_names"]

    hist = ts[ts["Store"] == store_id].copy().sort_values("Date").drop_duplicates(subset=["Date"])
    hist = hist[["Date", "Weekly_Sales"]].reset_index(drop=True)

    last_date = hist["Date"].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=7), periods=weeks, freq="W-FRI")

    sales_series = hist["Weekly_Sales"].tolist()  # will append predictions

    preds = []
    for d in future_dates:
        feats = {}

        feats.update(_time_features_for_date(d))

        # lag features
        for l in lags:
            feats[f"lag_{l}"] = sales_series[-l]

        # rolling features (based on last values)
        for r in rolls:
            window = sales_series[-r:]
            feats[f"roll_mean_{r}"] = float(np.mean(window))
            feats[f"roll_std_{r}"] = float(np.std(window))

        # order features exactly like training
        X_row = pd.DataFrame([feats])[feature_names]
        yhat = float(model.predict(X_row)[0])

        preds.append(yhat)
        sales_series.append(yhat)

    return pd.DataFrame({
        "Store": store_id,
        "Date": future_dates,
        "Forecast_Weekly_Sales": preds
    })