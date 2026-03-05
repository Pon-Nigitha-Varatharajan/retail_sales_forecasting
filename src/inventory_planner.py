# src/inventory_planner.py
import pandas as pd

def build_inventory_plan(
    forecast_df: pd.DataFrame,
    store_id: int,
    residual_std: float,
    service_level_z: float = 1.65,
) -> pd.DataFrame:
    """
    Convert forecast into inventory recommendation.
    """
    out = forecast_df.copy()
    out["Store"] = store_id

    safety_stock = service_level_z * residual_std
    out["Safety_Stock"] = safety_stock
    out["Recommended_Stock"] = out["Forecast_Weekly_Sales"] + safety_stock

    return out[["Store", "Date", "Forecast_Weekly_Sales", "Safety_Stock", "Recommended_Stock"]]