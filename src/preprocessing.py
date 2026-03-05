import pandas as pd

def merge_walmart(train: pd.DataFrame, features: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """
    Merge train + features + stores into a single dataframe.
    """
    df = pd.merge(train, features, on=["Store", "Date", "IsHoliday"], how="left")
    df = pd.merge(df, stores, on="Store", how="left")
    return df


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning: handle missing values and enforce dtypes.
    Keep it simple for Milestone 1.
    """
    # MarkDown columns often have NaNs. Filling with 0 is common for this dataset.
    markdown_cols = [c for c in df.columns if c.startswith("MarkDown")]
    for c in markdown_cols:
        df[c] = df[c].fillna(0.0)

    # Other numeric columns: leave NaNs for now (we can handle in later milestones),
    # but you can do light filling if you want:
    # df["CPI"] = df["CPI"].fillna(df["CPI"].median())

    # Ensure types
    df["Store"] = df["Store"].astype(int)
    df["Dept"] = df["Dept"].astype(int)
    df["IsHoliday"] = df["IsHoliday"].astype(bool)

    # Sort for time series sanity
    df = df.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)
    return df


def print_quick_report(df: pd.DataFrame) -> None:
    """
    Print quick sanity checks to the terminal.
    """
    print("\n=== QUICK DATA REPORT ===")
    print("Shape:", df.shape)
    print("Date range:", df["Date"].min().date(), "to", df["Date"].max().date())
    print("Stores:", df["Store"].nunique(), "| Depts:", df["Dept"].nunique())
    print("Missing values (top 10):")
    print(df.isna().sum().sort_values(ascending=False).head(10))
    print("=========================\n")