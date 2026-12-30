"""
Program: Load and explore a dataset

Problem: Take a first look at students.csv.
Concept: Data exploration.  Difficulty: Beginner
"""
from pathlib import Path

import pandas as pd

df = pd.read_csv(Path(__file__).resolve().parents[2] / "datasets" / "students.csv")
print("Shape:", df.shape)
print(df.head(3).to_string())
print("\nMissing values:\n" + df.isna().sum().to_string())
print("\nDuplicate rows:", df.duplicated().sum())

# Expected Output:
# Shape: (61, 5)
#    hours  attendance    city interest passed
# 0    7.2        71.0    Pune      Low    Yes
# 1    4.5        83.0   Delhi   Medium    Yes
# 2    7.9        82.0  Mumbai      Low    Yes
#
# Missing values:
# hours         2
# attendance    1
# city          0
# interest      0
# passed        0
#
# Duplicate rows: 1
