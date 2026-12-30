"""
Program 18: Tree regressor

Definition:
Concept: Regression. Difficulty: Beginner.

Purpose:
Problem: Tree regressor.
"""
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=42)
from sklearn.tree import DecisionTreeRegressor
m = DecisionTreeRegressor(max_depth=3, random_state=42).fit(X_tr, y_tr)
print(round(m.score(X_te, y_te), 3))
# Explanation: max_depth limits complexity.

# Expected Output:
# 0.365
