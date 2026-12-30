"""
K-Means Clustering

Definition:
Groups points around k centres.

Purpose:
Cluster the wine dataset without labels.
"""
import numpy as np
from sklearn.datasets import load_wine
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

X = StandardScaler().fit_transform(load_wine().data)
labels = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(X)
ids, counts = np.unique(labels, return_counts=True)
print("Label counts:", dict(zip(ids.tolist(), counts.tolist())))
keep = labels != -1  # -1 is DBSCAN noise
if len(set(labels[keep])) > 1:
    print(f"Silhouette (excluding noise): {silhouette_score(X[keep], labels[keep]):.3f}")

# Expected Output:
# Label counts: {0: 65, 1: 51, 2: 62}
# Silhouette (excluding noise): 0.285
