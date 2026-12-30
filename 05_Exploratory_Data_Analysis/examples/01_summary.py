"""
EDA: Dataset summary

Definition:
A first statistical look at data.

Purpose:
Explore the wine dataset.
"""
from sklearn.datasets import load_wine

df = load_wine(as_frame=True).frame
print("Shape:", df.shape)
print("Data types:", df.dtypes.astype(str).value_counts().to_dict())
print("Missing:", int(df.isna().sum().sum()), "Duplicates:", int(df.duplicated().sum()))
print(df[["alcohol", "malic_acid", "proline"]].describe().round(2))
print("Classes:", df["target"].value_counts().sort_index().to_dict())

# Expected Output:
# Shape: (178, 14)
# Data types: {'float64': 13, 'int64': 1}
# Missing: 0 Duplicates: 0
#        alcohol  malic_acid  proline
# count   178.00      178.00   178.00
# mean     13.00        2.34   746.89
# std       0.81        1.12   314.91
# min      11.03        0.74   278.00
# 25%      12.36        1.60   500.50
# 50%      13.05        1.87   673.50
# 75%      13.68        3.08   985.00
# max      14.83        5.80  1680.00
# Classes: {0: 59, 1: 71, 2: 48}
