"""
Program 19: Forest regressor

Definition:
Concept: Regression. Difficulty: Intermediate.

Purpose:
Problem: Forest regressor.
"""
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=42)
from sklearn.ensemble import RandomForestRegressor
print(round(RandomForestRegressor(random_state=42).fit(X_tr, y_tr).score(X_te, y_te), 3))
# Explanation: Averages many trees.

# Expected Output:
# 0.456
