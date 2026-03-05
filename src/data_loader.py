import pandas as pd
from .config import DATA_RAW_DIR

def load_walmart_raw():
    """Load raw Walmart CSV files."""
    train_path = DATA_RAW_DIR / "train.csv"
    features_path = DATA_RAW_DIR / "features.csv"
    stores_path = DATA_RAW_DIR / "stores.csv"

    train = pd.read_csv(train_path)
    features = pd.read_csv(features_path)
    stores = pd.read_csv(stores_path)

    # Parse dates
    train["Date"] = pd.to_datetime(train["Date"])
    features["Date"] = pd.to_datetime(features["Date"])

    return train, features, stores