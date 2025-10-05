# src/eda.py
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load data
df = pd.read_csv("data/sales.csv", parse_dates=["date"])
df = df.sort_values("date")

print("Rows:", len(df))
print(df.head())

# 2. Basic stats
print(df.describe())

# 3. Plot the whole series
plt.figure(figsize=(12,6))
plt.plot(df["date"], df["sales"], label="Sales")
plt.title("Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# 4. Optional: plot a rolling mean (trend smoothing)
df["rolling_mean"] = df["sales"].rolling(window=30).mean()  # 30-day window for daily data
plt.figure(figsize=(12,6))
plt.plot(df["date"], df["sales"], alpha=0.4, label="Sales")
plt.plot(df["date"], df["rolling_mean"], color="red", label="30-day Rolling Mean")
plt.title("Sales with Trend")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
