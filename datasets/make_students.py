"""
Dataset generator: students.csv

Creates a small SYNTHETIC (made-up) dataset with deliberate problems
(missing values, a duplicate row, an outlier, inconsistent text) so that
data cleaning can be practised. It does not describe real students.
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 60
hours = rng.uniform(1, 9, n).round(1)
attendance = rng.integers(50, 100, n).astype(float)
city = rng.choice(["Delhi", "Mumbai", "Pune"], n).astype(object)
level = rng.choice(["Low", "Medium", "High"], n)
score = 30 + 5 * hours + 0.2 * attendance + rng.normal(0, 6, n)
passed = np.where(score >= 70, "Yes", "No")

df = pd.DataFrame({"hours": hours, "attendance": attendance, "city": city,
                   "interest": level, "passed": passed})
df.loc[[3, 17], "hours"] = np.nan
df.loc[[8], "attendance"] = np.nan
df.loc[[12], "city"] = " pune "
df.loc[[25], "hours"] = 40.0                        # outlier (data entry error)
df = pd.concat([df, df.iloc[[5]]], ignore_index=True)  # duplicate row

df.to_csv(Path(__file__).with_name("students.csv"), index=False)
print("Saved", df.shape)
