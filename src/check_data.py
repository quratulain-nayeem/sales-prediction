# src/check_data.py
import pandas as pd

df = pd.read_csv("data/sales.csv")
# Parse dates & sort
df["date"] = pd.to_datetime(df["date"], errors="raise")
df = df.sort_values("date").reset_index(drop=True)

# Basic checks
assert df["date"].is_monotonic_increasing, "Dates must be sorted ascending"
assert df["sales"].dtype.kind in "fi", "Sales must be numeric"
assert not df["date"].duplicated().any(), "Duplicate dates found"

# Check frequency (rough check: diff mode)
diffs = df["date"].diff().dropna().value_counts()
print("Most common gap between rows:", diffs.index[0])

# Missing values?
print("Nulls per column:\n", df.isna().sum())

# Show a small preview
print(df.head(), "\n...\n", df.tail())
