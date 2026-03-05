# src/feature_engineering.py
import pandas as pd


def aggregate_store_weekly_sales(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate weekly sales per Store.
    Output columns: Store, Date, Weekly_Sales
    """
    ts = (
        df.groupby(["Store", "Date"], as_index=False)["Weekly_Sales"]
        .sum()
        .sort_values(["Store", "Date"])
        .reset_index(drop=True)
    )
    return ts


def add_time_features(ts: pd.DataFrame) -> pd.DataFrame:
    """
    Add calendar features (useful for ML).
    Assumes ts has at least: Store, Date, Weekly_Sales
    """
    out = ts.copy()
    out["year"] = out["Date"].dt.year
    out["month"] = out["Date"].dt.month
    out["weekofyear"] = out["Date"].dt.isocalendar().week.astype(int)
    return out


def make_lag_features_store(
    ts: pd.DataFrame,
    store_id: int,
    lags=(1, 2, 4, 8, 12),
    rolls=(4, 8, 12),
) -> pd.DataFrame:
    """
    Build supervised ML dataset for ONE store using lag + rolling features.

    Input:
      ts columns: Store, Date, Weekly_Sales (optionally already has year/month/weekofyear)
    Output:
      DataFrame with: Store, Date, Weekly_Sales, year, month, weekofyear, lag_*, roll_mean_*, roll_std_*
      (NaN rows from shifting are dropped)
    """
    df = ts[ts["Store"] == store_id].copy()
    df = df.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)

    # Ensure time features exist (create if missing)
    if not {"year", "month", "weekofyear"}.issubset(df.columns):
        df = add_time_features(df)

    # Lag features
    for l in lags:
        df[f"lag_{l}"] = df["Weekly_Sales"].shift(l)

    # Rolling stats (shift by 1 to avoid using current week in its own features)
    for r in rolls:
        df[f"roll_mean_{r}"] = df["Weekly_Sales"].shift(1).rolling(r).mean()
        df[f"roll_std_{r}"] = df["Weekly_Sales"].shift(1).rolling(r).std()

    # Drop initial rows with NaNs due to lags/rolls
    df = df.dropna().reset_index(drop=True)
    return df