"""
Example: Data cleaning

Definition: Fixing missing, duplicate, inconsistent and extreme values.
Purpose: Clean students.csv step by step (for demonstration;
when modelling, fit the median on training data only).
"""
from pathlib import Path

import numpy as np
import pandas as pd

df = pd.read_csv(Path(__file__).resolve().parents[2] / "datasets" / "students.csv")
print("Before:", df.shape, "missing:", int(df.isna().sum().sum()))

df = df.drop_duplicates()
df["city"] = df["city"].str.strip().str.title()     # " pune " -> "Pune"

q1, q3 = df["hours"].quantile([0.25, 0.75])
upper = q3 + 1.5 * (q3 - q1)
print("Possible outliers:", df.loc[df["hours"] > upper, "hours"].tolist())
df.loc[df["hours"] > 24, "hours"] = np.nan          # 40 hours a day is impossible

for col in ["hours", "attendance"]:
    df[col] = df[col].fillna(df[col].median())

print("After:", df.shape, "missing:", int(df.isna().sum().sum()))
print("Cities:", sorted(df["city"].unique().tolist()))

# Expected Output:
# Before: (61, 5) missing: 3
# Possible outliers: [40.0]
# After: (60, 5) missing: 0
# Cities: ['Delhi', 'Mumbai', 'Pune']
