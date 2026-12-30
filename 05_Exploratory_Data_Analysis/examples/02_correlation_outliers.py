"""
EDA: Correlation and outliers

Definition:
Measuring relationships and extreme values.

Purpose:
Find useful and unusual features.
"""
from sklearn.datasets import load_wine

df = load_wine(as_frame=True).frame
corr = df.corr()["target"].drop("target").abs().sort_values(ascending=False)
print(corr.head(3).round(3))

q1, q3 = df["malic_acid"].quantile([0.25, 0.75])
iqr = q3 - q1
mask = (df["malic_acid"] < q1 - 1.5 * iqr) | (df["malic_acid"] > q3 + 1.5 * iqr)
print("malic_acid outliers:", int(mask.sum()))
# The class labels are categories, so this correlation is only a rough screen.

# Expected Output:
# flavanoids                      0.847
# od280/od315_of_diluted_wines    0.788
# total_phenols                   0.719
# Name: target, dtype: float64
# malic_acid outliers: 3
