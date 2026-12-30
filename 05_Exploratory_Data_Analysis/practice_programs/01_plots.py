"""
EDA: Visualisation

Definition:
Charts show distributions and relationships.

Purpose:
Save plots with Matplotlib and Seaborn.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

df = load_iris(as_frame=True).frame
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
sns.histplot(df["petal length (cm)"], ax=axes[0])
sns.boxplot(data=df, x="target", y="petal width (cm)", ax=axes[1])
sns.heatmap(df.corr(), annot=True, fmt=".2f", ax=axes[2])
out = Path(__file__).resolve().parents[2] / "outputs"
out.mkdir(exist_ok=True)
fig.tight_layout()
fig.savefig(out / "iris_eda.png")
print("Saved outputs/iris_eda.png")

# Expected Output:
# Saved outputs/iris_eda.png
