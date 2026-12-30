"""
Customer Segmentation

Definition:
K-Means clustering.

Purpose:
Find customer groups. SYNTHETIC data.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
raw, _ = make_blobs(n_samples=300, centers=[[30, 25], [30, 80], [80, 25], [80, 80]],
                    cluster_std=7, random_state=42)
df = pd.DataFrame(raw, columns=["income", "spending"]).round(1)
df.to_csv(HERE / "data.csv", index=False)
print(df.describe().loc[["mean", "min", "max"]].round(1))

X = StandardScaler().fit_transform(df)
inertia = []
for k in range(2, 8):
    m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inertia.append(m.inertia_)
    print(f"k={k} inertia={m.inertia_:.1f} silhouette={silhouette_score(X, m.labels_):.3f}")
plt.plot(range(2, 8), inertia, marker="o")
plt.savefig(HERE / "elbow.png")
plt.close()

df["segment"] = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(X)
summary = df.groupby("segment")[["income", "spending"]].mean().round(1)
print(summary)
for seg, row in summary.iterrows():
    inc = "high" if row.income > 55 else "low"
    spend = "high" if row.spending > 52 else "low"
    action = {("high", "high"): "loyalty rewards", ("high", "low"): "targeted offers",
              ("low", "high"): "value bundles", ("low", "low"): "low-cost reminders"}[(inc, spend)]
    print(f"Segment {seg}: {inc} income, {spend} spending -> {action}")
plt.scatter(df.income, df.spending, c=df.segment)
plt.xlabel("Income")
plt.ylabel("Spending score")
plt.savefig(HERE / "segments.png")

# Expected Output:
#       income  spending
# mean    54.9      52.4
# min      7.3      10.7
# max    101.6     107.0
# k=2 inertia=317.3 silhouette=0.487
# k=3 inertia=171.1 silhouette=0.583
# k=4 inertia=37.7 silhouette=0.751
# k=5 inertia=34.0 silhouette=0.640
# k=6 inertia=30.4 silhouette=0.534
# k=7 inertia=26.9 silhouette=0.437
#          income  spending
# segment
# 0          80.5      25.3
# 1          30.5      80.4
# 2          29.0      24.9
# 3          79.7      78.9
# Segment 0: high income, low spending -> targeted offers
# Segment 1: low income, high spending -> value bundles
# Segment 2: low income, low spending -> low-cost reminders
# Segment 3: high income, high spending -> loyalty rewards
