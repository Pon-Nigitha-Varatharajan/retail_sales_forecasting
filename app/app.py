# app/app.py
from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# -----------------------------
# Paths
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

BEST_MODEL_CSV = DATA_DIR / "best_model_per_store.csv"
FORECAST_CSV = DATA_DIR / "bestmodel_forecast_12w_all_stores.csv"
INVENTORY_CSV = DATA_DIR / "bestmodel_inventory_plan_12w_all_stores.csv"
SARIMA_METRICS_CSV = DATA_DIR / "sarima_metrics_all_stores.csv"
XGB_METRICS_CSV = DATA_DIR / "xgb_metrics_all_stores.csv"


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # parse dates if present
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
    return df


def ensure_files_exist():
    missing = []
    for p in [BEST_MODEL_CSV, FORECAST_CSV, INVENTORY_CSV]:
        if not p.exists():
            missing.append(str(p))
    return missing


def line_chart(dates, values, title, y_label):
    plt.figure()
    plt.plot(dates, values)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(y_label)
    plt.tight_layout()
    st.pyplot(plt.gcf())
    plt.close()


def main():
    st.set_page_config(page_title="Retail Sales Forecasting Dashboard", layout="wide")
    st.title("🛍️ Retail Sales Forecasting + Inventory Planning (Multi-Store)")

    missing = ensure_files_exist()
    if missing:
        st.error(
            "Required output files are missing. Run `python main.py` first.\n\nMissing:\n- "
            + "\n- ".join(missing)
        )
        st.stop()

    best_df = load_csv(BEST_MODEL_CSV)
    forecast_df = load_csv(FORECAST_CSV)
    inventory_df = load_csv(INVENTORY_CSV)

    # Optional metrics (if available)
    sarima_df = load_csv(SARIMA_METRICS_CSV) if SARIMA_METRICS_CSV.exists() else None
    xgb_df = load_csv(XGB_METRICS_CSV) if XGB_METRICS_CSV.exists() else None

    # -----------------------------
    # Sidebar controls
    # -----------------------------
    st.sidebar.header("Controls")
    stores = sorted(best_df["Store"].astype(int).unique().tolist())
    store_id = st.sidebar.selectbox("Select Store", stores, index=0)

    service_level = st.sidebar.selectbox(
        "Service Level (Safety Stock Z)",
        options=[("90% (1.28)", 1.28), ("95% (1.65)", 1.65), ("97.5% (1.96)", 1.96)],
        index=1,
        format_func=lambda x: x[0],
    )[1]

    weeks = st.sidebar.slider("Forecast Horizon (weeks)", min_value=4, max_value=26, value=12, step=1)

    # -----------------------------
    # Filter per store
    # -----------------------------
    store_best = best_df[best_df["Store"].astype(int) == store_id].iloc[0]
    store_fc = forecast_df[forecast_df["Store"].astype(int) == store_id].sort_values("Date")
    store_inv = inventory_df[inventory_df["Store"].astype(int) == store_id].sort_values("Date")

    # If user selects different horizon, cut rows
    store_fc = store_fc.head(weeks).copy()
    store_inv = store_inv.head(weeks).copy()

    # Recompute safety stock + recommended stock in dashboard (so service level slider works)
    residual_std = float(store_best.get("Best_Residual_STD", store_best.get("Residual_STD", 0.0)))
    safety_stock = service_level * residual_std
    store_inv = store_inv.copy()
    store_inv["Safety_Stock"] = safety_stock
    store_inv["Recommended_Stock"] = store_fc["Forecast_Weekly_Sales"].values + safety_stock

    # -----------------------------
    # Top KPIs
    # -----------------------------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Store", str(store_id))
    c2.metric("Selected Model", str(store_best["BestModel"]))
    c3.metric("Best RMSE", f"{float(store_best['Best_RMSE']):,.2f}")
    c4.metric("Safety Stock (per week)", f"{safety_stock:,.2f}")

    st.divider()

    # -----------------------------
    # Overall Summary
    # -----------------------------
    left, right = st.columns([1.2, 1])

    with left:
        st.subheader("📌 Model Selection Summary (All Stores)")
        counts = best_df["BestModel"].value_counts().reset_index()
        counts.columns = ["Model", "Count"]
        st.dataframe(counts, use_container_width=True)

        st.caption("Tip: This is a strong resume line: “XGBoost won for 35 stores; SARIMA for 10 stores.”")

    with right:
        st.subheader("📊 Store Ranking by Best RMSE")
        top_best = best_df.sort_values("Best_RMSE").head(10)[["Store", "BestModel", "Best_RMSE"]]
        top_worst = best_df.sort_values("Best_RMSE", ascending=False).head(10)[["Store", "BestModel", "Best_RMSE"]]
        tab1, tab2 = st.tabs(["Best 10", "Worst 10"])
        with tab1:
            st.dataframe(top_best, use_container_width=True)
        with tab2:
            st.dataframe(top_worst, use_container_width=True)

    st.divider()

    # -----------------------------
    # Forecast & Inventory
    # -----------------------------
    st.subheader("📈 Forecast & 📦 Inventory Plan (Selected Store)")

    colA, colB = st.columns([1.2, 1])

    with colA:
        line_chart(
            store_fc["Date"],
            store_fc["Forecast_Weekly_Sales"],
            title=f"Store {store_id}: Forecasted Weekly Sales ({weeks} weeks) - {store_best['BestModel']}",
            y_label="Forecast Weekly Sales",
        )

    with colB:
        line_chart(
            store_inv["Date"],
            store_inv["Recommended_Stock"],
            title=f"Store {store_id}: Recommended Stock (Forecast + Safety Stock)",
            y_label="Recommended Stock",
        )

    st.subheader("📋 Inventory Table")
    st.dataframe(store_inv[["Date", "Forecast_Weekly_Sales", "Safety_Stock", "Recommended_Stock"]], use_container_width=True)

    # Download buttons
    st.download_button(
        label="⬇️ Download Forecast (This Store)",
        data=store_fc.to_csv(index=False).encode("utf-8"),
        file_name=f"store_{store_id}_forecast_{weeks}w.csv",
        mime="text/csv",
    )

    st.download_button(
        label="⬇️ Download Inventory Plan (This Store)",
        data=store_inv.to_csv(index=False).encode("utf-8"),
        file_name=f"store_{store_id}_inventory_{weeks}w.csv",
        mime="text/csv",
    )

    st.divider()

    # -----------------------------
    # Optional: Compare SARIMA vs XGBoost metrics for selected store
    # -----------------------------
    st.subheader("🧪 Store Model Metrics (Optional)")
    if sarima_df is None or xgb_df is None:
        st.info("Optional metrics files not found (sarima_metrics_all_stores.csv / xgb_metrics_all_stores.csv).")
    else:
        s_row = sarima_df[sarima_df["Store"].astype(int) == store_id]
        x_row = xgb_df[xgb_df["Store"].astype(int) == store_id]

        mcol1, mcol2 = st.columns(2)
        with mcol1:
            st.markdown("**SARIMA**")
            st.dataframe(s_row[["Store", "MAE", "RMSE", "UsedFallback", "Order", "SeasonalOrder"]], use_container_width=True)
        with mcol2:
            st.markdown("**XGBoost**")
            st.dataframe(x_row[["Store", "XGB_MAE", "XGB_RMSE"]], use_container_width=True)

    st.caption("Dashboard reads outputs generated by your pipeline. Re-run `python main.py` anytime to refresh data.")


if __name__ == "__main__":
    main()