"""
Program 21: Logistic regression

Definition:
Concept: Classification. Difficulty: Beginner.

Purpose:
Problem: Logistic regression.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
m = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_tr, y_tr)
print(round(m.score(X_te, y_te), 3))
# Explanation: Scaling is inside the pipeline.

# Expected Output:
# 0.986
