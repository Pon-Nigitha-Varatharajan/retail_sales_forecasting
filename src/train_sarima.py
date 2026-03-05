# src/train_sarima.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import joblib
import warnings

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Reduce noisy warnings during batch training
warnings.simplefilter("ignore", ConvergenceWarning)
warnings.filterwarnings("ignore", message="Too few observations to estimate starting parameters")


def train_sarima_for_store(
    ts: pd.DataFrame,
    store_id: int,
    models_dir: Path,
    figures_dir: Path,
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 52),
    test_size: float = 0.2,
    save_plot: bool = False,
    rmse_sanity_threshold: float = 5_000_000.0,  # if RMSE explodes, fallback
):
    """
    Train SARIMA for ONE store with fallback strategy.

    Primary model:
      order=(1,1,1), seasonal=(1,1,1,52)

    Fallback model (more stable):
      order=(1,0,0), seasonal=(1,0,0,52)

    Returns metrics + residual std (useful for safety stock).
    Also returns which order/seasonal_order was used.
    """

    store_df = ts[ts["Store"] == store_id].copy()
    store_df = store_df.sort_values("Date").drop_duplicates(subset=["Date"])

    store_df = store_df.set_index("Date")
    y = store_df["Weekly_Sales"].asfreq("W-FRI").interpolate()

    n = len(y)
    if n < 70:
        raise ValueError(f"Store {store_id}: too few observations ({n}) for seasonal SARIMA.")

    split_idx = int(n * (1 - test_size))
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]

    def fit_sarima(y_train_series, ord_, seas_):
        model = SARIMAX(
            y_train_series,
            order=ord_,
            seasonal_order=seas_,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        return model.fit(disp=False)

    used_order = order
    used_seasonal = seasonal_order
    used_fallback = False

    # ---------- Try primary model ----------
    try:
        results = fit_sarima(y_train, used_order, used_seasonal)
        y_pred = results.predict(start=y_test.index[0], end=y_test.index[-1])

        mae = mean_absolute_error(y_test, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    except Exception:
        mae, rmse = np.inf, np.inf
        results = None
        y_pred = None

    # ---------- Sanity check + fallback ----------
    if (not np.isfinite(rmse)) or (rmse > rmse_sanity_threshold):
        fallback_order = (1, 0, 0)
        fallback_seasonal = (1, 0, 0, 52)

        used_order = fallback_order
        used_seasonal = fallback_seasonal
        used_fallback = True

        results = fit_sarima(y_train, used_order, used_seasonal)
        y_pred = results.predict(start=y_test.index[0], end=y_test.index[-1])

        mae = mean_absolute_error(y_test, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    # Residual std on test window (for safety stock)
    resid = (y_test - y_pred)
    resid_std = float(np.std(resid))

    # Save model
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"sarima_store_{store_id}.pkl"
    joblib.dump(results, model_path)

    # Optional plot
    plot_path = None
    if save_plot:
        figures_dir.mkdir(parents=True, exist_ok=True)
        plot_path = figures_dir / f"sarima_store_{store_id}.png"

        plt.figure()
        plt.plot(y_train.index, y_train.values, label="Train")
        plt.plot(y_test.index, y_test.values, label="Test")
        plt.plot(y_pred.index, y_pred.values, label="Forecast")
        plt.title(
            f"SARIMA Forecast vs Actual (Store {store_id})"
            + (" [FALLBACK]" if used_fallback else "")
        )
        plt.xlabel("Date")
        plt.ylabel("Weekly Sales")
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_path, dpi=200)
        plt.close()

    return {
        "Store": store_id,
        "MAE": float(mae),
        "RMSE": float(rmse),
        "Residual_STD": resid_std,
        "UsedFallback": used_fallback,
        "Order": str(used_order),
        "SeasonalOrder": str(used_seasonal),
        "ModelPath": str(model_path),
        "PlotPath": str(plot_path) if plot_path else "",
        "n_obs": int(n),
    }