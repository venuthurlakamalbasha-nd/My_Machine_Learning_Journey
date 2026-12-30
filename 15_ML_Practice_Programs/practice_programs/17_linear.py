"""
Program 17: Train linear regression

Definition:
Concept: Regression. Difficulty: Beginner.

Purpose:
Problem: Train linear regression.
"""
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=42)
from sklearn.linear_model import LinearRegression
print(round(LinearRegression().fit(X_tr, y_tr).score(X_te, y_te), 3))
# Explanation: score returns R².

# Expected Output:
# 0.485
