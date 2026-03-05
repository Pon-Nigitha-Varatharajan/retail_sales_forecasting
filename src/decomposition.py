# src/decomposition.py
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from statsmodels.tsa.seasonal import STL

def stl_decompose_store(ts_store: pd.DataFrame, out_dir: Path, store_id: int, period: int = 52):
    """
    STL decomposition for ONE store series.
    ts_store columns: Date, Weekly_Sales (unique per Date).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure unique dates
    ts_store = ts_store.sort_values("Date").drop_duplicates(subset=["Date"])

    series = ts_store.set_index("Date")["Weekly_Sales"].asfreq("W-FRI")

    # fill missing weeks safely
    series = series.interpolate()

    stl = STL(series, period=period, robust=True)
    res = stl.fit()

    trend_path = out_dir / f"decomposition_trend_store_{store_id}.png"
    seasonal_path = out_dir / f"decomposition_seasonal_store_{store_id}.png"
    resid_path = out_dir / f"decomposition_residual_store_{store_id}.png"

    plt.figure()
    plt.plot(res.trend)
    plt.title(f"STL Trend (Store {store_id})")
    plt.tight_layout()
    plt.savefig(trend_path, dpi=200)
    plt.close()

    plt.figure()
    plt.plot(res.seasonal)
    plt.title(f"STL Seasonal (Store {store_id})")
    plt.tight_layout()
    plt.savefig(seasonal_path, dpi=200)
    plt.close()

    plt.figure()
    plt.plot(res.resid)
    plt.title(f"STL Residual (Store {store_id})")
    plt.tight_layout()
    plt.savefig(resid_path, dpi=200)
    plt.close()

    return trend_path, seasonal_path, resid_path