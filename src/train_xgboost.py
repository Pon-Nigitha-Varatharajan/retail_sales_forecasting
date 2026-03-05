# src/train_xgboost.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import joblib

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

def train_xgboost_for_store(
    feat_df: pd.DataFrame,
    store_id: int,
    models_dir: Path,
    figures_dir: Path,
    test_size: float = 0.2
):
    """
    Train XGBoost on lag/rolling features for ONE store.
    feat_df must include: Date, Weekly_Sales and feature columns.
    """
    df = feat_df.copy().sort_values("Date")

    # Target and features
    y = df["Weekly_Sales"].values
    X = df.drop(columns=["Store", "Date", "Weekly_Sales"]).values
    feature_names = df.drop(columns=["Store", "Date", "Weekly_Sales"]).columns.tolist()

    # Time-based split
    n = len(df)
    split_idx = int(n * (1 - test_size))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    test_dates = df["Date"].iloc[split_idx:]

    # Model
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

    # Predict
    y_pred = model.predict(X_test)

    # Metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    print(f"\n📌 Store {store_id} XGBoost Results")
    print("MAE :", round(mae, 2))
    print("RMSE:", round(rmse, 2))

    # Save model
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"xgb_store_{store_id}.pkl"
    joblib.dump({"model": model, "feature_names": feature_names}, model_path)

    # Plot forecast vs actual
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_path = figures_dir / f"xgb_store_{store_id}.png"

    plt.figure()
    plt.plot(test_dates.values, y_test, label="Actual")
    plt.plot(test_dates.values, y_pred, label="Forecast")
    plt.title(f"XGBoost Forecast vs Actual (Store {store_id})")
    plt.xlabel("Date")
    plt.ylabel("Weekly Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=200)
    plt.close()

    print(f"✅ Saved XGBoost model: {model_path}")
    print(f"✅ Saved forecast plot: {plot_path}")

    return mae, rmse