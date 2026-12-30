"""
Program 34: Silhouette by k

Definition:
Concept: Clustering. Difficulty: Intermediate.

Purpose:
Problem: Silhouette by k.
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
for k in [2,3,4]:
    print(k, round(silhouette_score(X, KMeans(k, n_init=10, random_state=42).fit_predict(X)), 3))
# Explanation: Higher means better separation.

# Expected Output:
# 2 0.681
# 3 0.553
# 4 0.498
