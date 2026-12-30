"""
Program 35: PCA to two parts

Definition:
Concept: Dimensionality reduction. Difficulty: Intermediate.

Purpose:
Problem: PCA to two parts.
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.decomposition import PCA
print(PCA(2).fit(X_tr).explained_variance_ratio_.round(3))
# Explanation: Shows variance per component.

# Expected Output:
# [0.929 0.05 ]
