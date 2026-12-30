"""
Program 33: K-Means

Definition:
Concept: Clustering. Difficulty: Beginner.

Purpose:
Problem: K-Means.
"""
from sklearn.cluster import KMeans
X = [[1,1],[1,2],[8,8],[9,8]]
print(KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(X))
# Explanation: Cluster ids are arbitrary.

# Expected Output:
# [0 0 1 1]
