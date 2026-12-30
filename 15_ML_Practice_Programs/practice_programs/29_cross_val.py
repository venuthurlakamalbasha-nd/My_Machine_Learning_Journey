"""
Program 29: Cross-validate

Definition:
Concept: Validation. Difficulty: Intermediate.

Purpose:
Problem: Cross-validate.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
print(cross_val_score(DecisionTreeClassifier(random_state=42), X_tr, y_tr, cv=5).round(3))
# Explanation: One score per fold.

# Expected Output:
# [0.884 0.953 0.929 0.918 0.965]
