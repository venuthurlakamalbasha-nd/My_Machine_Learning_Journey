"""
Feature creation and transformation

Definition:
Building better columns.

Purpose:
Use date features and a log transform.
"""
import numpy as np
import pandas as pd

df = pd.DataFrame({"date": pd.to_datetime(["2026-01-03", "2026-02-16", "2026-07-25"]),
                   "price": [200, 500, 20000], "qty": [2, 5, 1], "city": ["Pune", "Delhi", "Pune"]})
df["month"] = df["date"].dt.month
df["is_weekend"] = (df["date"].dt.dayofweek >= 5).astype(int)
df["revenue"] = df["price"] * df["qty"]         # numerical feature
df["log_price"] = np.log1p(df["price"])         # reduces skew
df = pd.get_dummies(df, columns=["city"], dtype=int)  # categorical feature
print(df.drop(columns="date").round(2).to_string(index=False))
print("Skew before/after:", round(df["price"].skew(), 2), round(df["log_price"].skew(), 2))

# Expected Output:
#  price  qty  month  is_weekend  revenue  log_price  city_Delhi  city_Pune
#    200    2      1           1      400       5.30           0          1
#    500    5      2           0     2500       6.22           1          0
#  20000    1      7           1    20000       9.90           0          1
# Skew before/after: 1.73 1.46
