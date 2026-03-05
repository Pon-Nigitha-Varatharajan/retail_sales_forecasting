# src/model_selector.py
import pandas as pd

def select_best_model_per_store(sarima_metrics: pd.DataFrame, xgb_metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Merge SARIMA + XGB metrics and pick best per store based on RMSE.
    """
    df = sarima_metrics.merge(xgb_metrics, on="Store", how="left")

    # decide best model by RMSE
    df["BestModel"] = df.apply(
        lambda r: "XGBoost" if (pd.notna(r.get("XGB_RMSE")) and r["XGB_RMSE"] < r["RMSE"]) else "SARIMA",
        axis=1
    )

    df["Best_RMSE"] = df.apply(
        lambda r: r["XGB_RMSE"] if r["BestModel"] == "XGBoost" else r["RMSE"],
        axis=1
    )

    df["Best_MAE"] = df.apply(
        lambda r: r["XGB_MAE"] if r["BestModel"] == "XGBoost" else r["MAE"],
        axis=1
    )

    df["Best_Residual_STD"] = df.apply(
        lambda r: r["XGB_Residual_STD"] if r["BestModel"] == "XGBoost" else r["Residual_STD"],
        axis=1
    )

    return df