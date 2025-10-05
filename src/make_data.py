# src/make_data.py
from pathlib import Path
import numpy as np
import pandas as pd

# Make sure data folder exists
OUT = Path("data")
OUT.mkdir(parents=True, exist_ok=True)

# ---- CONFIG: you can adjust these
FREQ = "D"  # daily
start = "2021-01-01"
periods = 365  # 1 year of daily data

rng = pd.date_range(start=start, periods=periods, freq=FREQ)

# Simple synthetic pattern: upward trend + noise
trend = np.linspace(100, 300, len(rng))
noise = np.random.normal(0, 10, len(rng))
sales = trend + noise

df = pd.DataFrame({"date": rng, "sales": sales})
df.to_csv(OUT / "sales.csv", index=False)
print("Wrote", OUT / "sales.csv", "with", len(df), "rows")
print(df.head())
