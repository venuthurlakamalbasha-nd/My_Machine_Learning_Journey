"""
Project baseline

Definition:
The score to beat.

Purpose:
Always report one.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_score

X, y = load_breast_cancer(return_X_y=True)
print(round(cross_val_score(DummyClassifier(), X, y, cv=5).mean(), 3))

# Expected Output:
# 0.627
