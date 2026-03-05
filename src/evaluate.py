# src/evaluate.py
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def plot_sales_over_time(ts: pd.DataFrame, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "sales_over_time.png"

    plt.figure()
    plt.plot(ts["Date"], ts["Weekly_Sales"])
    plt.title("Total Weekly Sales Over Time")
    plt.xlabel("Date")
    plt.ylabel("Weekly Sales")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()

    return fig_path

def plot_holiday_vs_nonholiday(df: pd.DataFrame, out_dir: Path) -> Path:
    """
    Compare average sales in holiday weeks vs non-holiday weeks (total across stores).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "holiday_vs_nonholiday.png"

    tmp = df.groupby(["Date", "IsHoliday"], as_index=False)["Weekly_Sales"].sum()
    summary = tmp.groupby("IsHoliday", as_index=False)["Weekly_Sales"].mean()
    summary["IsHoliday"] = summary["IsHoliday"].map({False: "Non-Holiday", True: "Holiday"})

    plt.figure()
    plt.bar(summary["IsHoliday"], summary["Weekly_Sales"])
    plt.title("Average Total Weekly Sales: Holiday vs Non-Holiday")
    plt.xlabel("")
    plt.ylabel("Avg Weekly Sales")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()

    return fig_path 
def save_model_comparison(store_id: int, sarima_mae: float, sarima_rmse: float,
                          xgb_mae: float, xgb_rmse: float, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame([
        {"Store": store_id, "Model": "SARIMA", "MAE": sarima_mae, "RMSE": sarima_rmse},
        {"Store": store_id, "Model": "XGBoost", "MAE": xgb_mae, "RMSE": xgb_rmse},
    ])

    df.to_csv(out_path, index=False)
    print(f"✅ Saved model comparison table: {out_path}")
    return df