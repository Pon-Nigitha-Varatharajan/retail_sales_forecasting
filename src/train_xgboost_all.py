# src/train_xgboost_all.py
import numpy as np
import pandas as pd
from pathlib import Path
import joblib

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def train_xgboost_for_store(
    feat_df: pd.DataFrame,
    store_id: int,
    models_dir: Path,
    test_size: float = 0.2
):
    """
    Train XGBoost for ONE store.
    feat_df must include: Store, Date, Weekly_Sales + feature columns.
    """
    df = feat_df.copy().sort_values("Date")

    y = df["Weekly_Sales"].values
    X_df = df.drop(columns=["Store", "Date", "Weekly_Sales"])
    X = X_df.values
    feature_names = X_df.columns.tolist()

    n = len(df)
    split_idx = int(n * (1 - test_size))

    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    model = XGBRegressor(
        n_estimators=800,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        objective="reg:squarederror",
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    # Save model + features
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"xgb_store_{store_id}.pkl"
    joblib.dump({"model": model, "feature_names": feature_names}, model_path)

    # Residual std for safety stock
    resid_std = float(np.std(y_test - y_pred))

    return {
        "Store": store_id,
        "XGB_MAE": float(mae),
        "XGB_RMSE": float(rmse),
        "XGB_Residual_STD": resid_std,
        "XGB_ModelPath": str(model_path),
        "n_obs_ml": int(n),
    }


def train_xgboost_all_stores(
    ts: pd.DataFrame,
    make_lag_features_store_fn,
    models_dir: Path,
    test_size: float = 0.2
) -> pd.DataFrame:
    """
    Train XGBoost for all stores and return metrics dataframe.
    """
    stores = sorted(ts["Store"].unique().tolist())
    all_rows = []

    for sid in stores:
        try:
            feat_df = make_lag_features_store_fn(ts, store_id=sid)
            row = train_xgboost_for_store(feat_df, store_id=sid, models_dir=models_dir, test_size=test_size)
            all_rows.append(row)
            print(f"✅ XGB Store {sid} | RMSE={row['XGB_RMSE']:.2f}")
        except Exception as e:
            print(f"❌ XGB Store {sid} failed: {e}")

    return pd.DataFrame(all_rows)