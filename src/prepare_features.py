# src/prepare_features.py
from pathlib import Path
import pandas as pd
import numpy as np

DATA = Path("data")
OUT = DATA / "processed"
OUT.mkdir(parents=True, exist_ok=True)

# ---- CONFIG ----
HORIZON = 14        # predict sales H days ahead
TEST_DAYS = 90      # last N days as test set (future holdout)
ROLL_SHORT = 7      # short-term rolling window
ROLL_LONG = 28      # longer trend window

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Date parts (help capture weekly/monthly patterns)
    df["dow"] = df["date"].dt.dayofweek          # 0=Mon
    df["dom"] = df["date"].dt.day                # day of month
    df["month"] = df["date"].dt.month

    # Lag features (what happened recently)
    for lag in [1, 7, 14, 28]:
        df[f"lag_{lag}"] = df["sales"].shift(lag)

    # Rolling statistics (local level/trend)
    df[f"rollmean_{ROLL_SHORT}"] = df["sales"].shift(1).rolling(ROLL_SHORT).mean()
    df[f"rollstd_{ROLL_SHORT}"]  = df["sales"].shift(1).rolling(ROLL_SHORT).std()
    df[f"rollmean_{ROLL_LONG}"]  = df["sales"].shift(1).rolling(ROLL_LONG).mean()

    # Target: sales HORIZON days ahead
    df["target"] = df["sales"].shift(-HORIZON)

    # Drop rows with NaNs introduced by shifting/rolling
    df = df.dropna().reset_index(drop=True)
    return df

def time_split(df: pd.DataFrame, test_days: int):
    # Keep the last `test_days` as test (pure future)
    cutoff_date = df["date"].max() - pd.Timedelta(days=test_days - 1)
    train = df[df["date"] < cutoff_date].copy()
    test  = df[df["date"] >= cutoff_date].copy()
    return train, test, cutoff_date

if __name__ == "__main__":
    raw = pd.read_csv(DATA / "sales.csv", parse_dates=["date"])
    feats = make_features(raw)

    train, test, cutoff = time_split(feats, TEST_DAYS)

    # Save for transparency/debugging
    feats.to_csv(OUT / "features_all.csv", index=False)
    train.to_csv(OUT / "train.csv", index=False)
    test.to_csv(OUT / "test.csv", index=False)

    print(f"Total rows with features: {len(feats)}")
    print(f"Train rows: {len(train)}  |  Test rows (last {TEST_DAYS} days): {len(test)}")
    print("Cutoff date for split:", cutoff.date())
    print("\nFeature columns:")
    feat_cols = [c for c in train.columns if c not in ["date", "sales", "target"]]
    print(feat_cols[:10], "... total:", len(feat_cols))
    print("\nPreview:\n", train.head(3))
