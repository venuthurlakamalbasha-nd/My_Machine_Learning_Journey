"""
Elbow method

Definition:
Inertia against k.

Purpose:
Choose a cluster count.
"""
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

X = StandardScaler().fit_transform(load_wine().data)
for k in range(1, 7):
    print(k, round(KMeans(n_clusters=k, n_init=10, random_state=42).fit(X).inertia_, 1))

# Expected Output:
# 1 2314.0
# 2 1658.8
# 3 1277.9
# 4 1175.4
# 5 1109.5
# 6 1046.0
