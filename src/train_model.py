# src/train_model.py
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

DATA = Path("data/processed")

# 1. Load prepared train/test sets
train = pd.read_csv(DATA / "train.csv", parse_dates=["date"])
test  = pd.read_csv(DATA / "test.csv", parse_dates=["date"])

# 2. Choose feature columns (exclude date, sales, target)
feature_cols = [c for c in train.columns if c not in ["date", "sales", "target"]]

X_train = train[feature_cols]
y_train = train["target"]
X_test  = test[feature_cols]
y_test  = test["target"]

# 3. Build pipeline: scale features + Ridge regression
model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", Ridge(alpha=1.0))
])

# 4. Fit on train data
model.fit(X_train, y_train)

# 5. Predict on test
y_pred = model.predict(X_test)

# 6. Evaluate
mae = mean_absolute_error(y_test, y_pred)
from sklearn.metrics import mean_squared_error
import numpy as np

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print(f"Test MAE: {mae:,.2f}")
print(f"Test RMSE: {rmse:,.2f}")
print(f"Test MAPE: {mape:,.2f}%")

# 7. Preview actual vs predicted
preview = pd.DataFrame({
    "date": test["date"],
    "actual": y_test,
    "predicted": y_pred
})
print(preview.head(10))


import matplotlib.pyplot as plt

# Merge test dates with predictions for plotting
plot_df = pd.DataFrame({
    "date": test["date"],
    "actual": y_test,
    "predicted": y_pred
})

plt.figure(figsize=(12,6))
plt.plot(plot_df["date"], plot_df["actual"], label="Actual", color="black")
plt.plot(plot_df["date"], plot_df["predicted"], label="Predicted", color="blue", alpha=0.7)
plt.title("Forecast vs Actual Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
