# src/forecast.py
import pandas as pd

def forecast_next_weeks_sarima(results, last_date: pd.Timestamp, weeks: int = 12) -> pd.DataFrame:
    """
    Forecast next `weeks` points from fitted SARIMAXResults.
    Returns a DataFrame with Date + Forecast.
    """
    future_idx = pd.date_range(
        start=last_date + pd.Timedelta(days=7),
        periods=weeks,
        freq="W-FRI"
    )

    # statsmodels: get_forecast provides mean and interval if needed
    fc = results.get_forecast(steps=weeks)
    mean = fc.predicted_mean

    out = pd.DataFrame({
        "Date": future_idx,
        "Forecast_Weekly_Sales": mean.values
    })
    return out