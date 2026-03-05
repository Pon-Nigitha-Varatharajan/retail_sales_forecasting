# main.py

from src.data_loader import load_walmart_raw
from src.preprocessing import merge_walmart, basic_clean, print_quick_report
from src.config import DATA_PROCESSED_DIR, REPORTS_FIGURES_DIR, MODELS_DIR
from src.feature_engineering import (
    add_time_features,
    aggregate_store_weekly_sales,
    make_lag_features_store,
)
from src.evaluate import plot_sales_over_time, plot_holiday_vs_nonholiday
from src.decomposition import stl_decompose_store

from src.train_sarima import train_sarima_for_store
from src.forecast import forecast_next_weeks_sarima
from src.inventory_planner import build_inventory_plan

from src.train_xgboost_all import train_xgboost_all_stores
from src.forecast_xgboost import forecast_next_weeks_xgb
from src.model_selector import select_best_model_per_store

import joblib
import pandas as pd


def main():
    # Ensure folders exist
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------
    # Milestone 1: Load + clean
    # -----------------------------
    train, features, stores = load_walmart_raw()
    df = merge_walmart(train, features, stores)
    df = basic_clean(df)
    print_quick_report(df)

    cleaned_path = DATA_PROCESSED_DIR / "cleaned.parquet"
    df.to_parquet(cleaned_path, index=False)
    print(f"✅ Saved cleaned merged data to: {cleaned_path}")

    # -----------------------------
    # Milestone 2: Aggregate (Store-level)
    # -----------------------------
    ts = aggregate_store_weekly_sales(df)
    ts = add_time_features(ts)

    ts_path = DATA_PROCESSED_DIR / "store_level_ts.parquet"
    ts.to_parquet(ts_path, index=False)
    print(f"✅ Saved store-level time series to: {ts_path}")

    # -----------------------------
    # Milestone 3: EDA plots
    # -----------------------------
    p1 = plot_sales_over_time(ts, REPORTS_FIGURES_DIR)
    p2 = plot_holiday_vs_nonholiday(df, REPORTS_FIGURES_DIR)
    print(f"✅ Saved plot: {p1}")
    print(f"✅ Saved plot: {p2}")

    # -----------------------------
    # Milestone 4: Decomposition (only for Store 1 visualization)
    # -----------------------------
    store_id_for_viz = 1
    ts_one = ts[ts["Store"] == store_id_for_viz][["Date", "Weekly_Sales"]]
    tpath, spath, rpath = stl_decompose_store(ts_one, REPORTS_FIGURES_DIR, store_id=store_id_for_viz, period=52)
    print(f"✅ Saved decomposition plots for Store {store_id_for_viz}:\n- {tpath}\n- {spath}\n- {rpath}")

    # ============================================================
    # A) Train SARIMA for ALL stores (with fallback inside function)
    # ============================================================
    stores_list = sorted(ts["Store"].unique().tolist())
    sarima_rows = []

    for sid in stores_list:
        try:
            row = train_sarima_for_store(
                ts=ts,
                store_id=sid,
                models_dir=MODELS_DIR,
                figures_dir=REPORTS_FIGURES_DIR,
                save_plot=False,
            )
            sarima_rows.append(row)
            print(f"✅ SARIMA Store {sid} | RMSE={row['RMSE']:.2f}")
        except Exception as e:
            print(f"❌ SARIMA Store {sid} failed: {e}")

    sarima_metrics_df = pd.DataFrame(sarima_rows)
    sarima_metrics_out = DATA_PROCESSED_DIR / "sarima_metrics_all_stores.csv"
    sarima_metrics_df.to_csv(sarima_metrics_out, index=False)
    print(f"\n✅ Saved SARIMA metrics: {sarima_metrics_out}")

    # ============================================================
    # B) Train XGBoost for ALL stores
    # ============================================================
    xgb_metrics_df = train_xgboost_all_stores(
        ts=ts,
        make_lag_features_store_fn=make_lag_features_store,
        models_dir=MODELS_DIR,
        test_size=0.2,
    )

    xgb_metrics_out = DATA_PROCESSED_DIR / "xgb_metrics_all_stores.csv"
    xgb_metrics_df.to_csv(xgb_metrics_out, index=False)
    print(f"✅ Saved XGBoost metrics: {xgb_metrics_out}")

    # ============================================================
    # C) Select best model per store (based on RMSE)
    # ============================================================
    best_df = select_best_model_per_store(sarima_metrics_df, xgb_metrics_df)
    best_out = DATA_PROCESSED_DIR / "best_model_per_store.csv"
    best_df.to_csv(best_out, index=False)
    print(f"✅ Saved best model selection: {best_out}")

    print("\n📌 Best model counts:")
    print(best_df["BestModel"].value_counts())

    # ============================================================
    # D) Forecast next 12 weeks using BEST model per store
    # ============================================================
    all_forecasts = []
    all_inventory = []

    for _, row in best_df.iterrows():
        sid = int(row["Store"])
        best_model = row["BestModel"]
        resid_std = float(row["Best_Residual_STD"])

        if best_model == "SARIMA":
            model = joblib.load(row["ModelPath"])
            last_date = ts[ts["Store"] == sid]["Date"].max()
            fc_df = forecast_next_weeks_sarima(model, last_date=last_date, weeks=12)
            fc_df["Store"] = sid
        else:
            bundle = joblib.load(row["XGB_ModelPath"])
            fc_df = forecast_next_weeks_xgb(ts, store_id=sid, model_bundle=bundle, weeks=12)

        all_forecasts.append(fc_df)

        inv_df = build_inventory_plan(
            forecast_df=fc_df[["Date", "Forecast_Weekly_Sales"]],
            store_id=sid,
            residual_std=resid_std,
            service_level_z=1.65,
        )
        all_inventory.append(inv_df)

    forecast_df = pd.concat(all_forecasts, ignore_index=True)
    forecast_out = DATA_PROCESSED_DIR / "bestmodel_forecast_12w_all_stores.csv"
    forecast_df.to_csv(forecast_out, index=False)
    print(f"\n✅ Saved BEST-MODEL 12-week forecasts: {forecast_out}")

    inventory_df = pd.concat(all_inventory, ignore_index=True)
    inventory_out = DATA_PROCESSED_DIR / "bestmodel_inventory_plan_12w_all_stores.csv"
    inventory_df.to_csv(inventory_out, index=False)
    print(f"✅ Saved BEST-MODEL inventory plan: {inventory_out}")


if __name__ == "__main__":
    main()