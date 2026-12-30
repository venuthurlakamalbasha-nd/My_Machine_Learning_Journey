"""
Program 22: KNN classifier

Definition:
Concept: Classification. Difficulty: Beginner.

Purpose:
Problem: KNN classifier.
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.neighbors import KNeighborsClassifier
print(round(KNeighborsClassifier().fit(X_tr, y_tr).score(X_te, y_te), 3))
# Explanation: Neighbours vote.

# Expected Output:
# 0.974
