"""
Program 16: Split a dataset

Definition:
Concept: Train-test split. Difficulty: Beginner.

Purpose:
Problem: Split a dataset.
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
print(X_tr.shape, X_te.shape)
# Explanation: stratify keeps class balance.

# Expected Output:
# (112, 4) (38, 4)
