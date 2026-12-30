"""
Example: Traditional Programming vs Machine Learning

Definition: In traditional programming you write the rule.
In ML the computer estimates the rule from examples.
Purpose: Convert Celsius to Fahrenheit both ways.
"""
import numpy as np
from sklearn.linear_model import LinearRegression


def rule_based(celsius):
    return celsius * 9 / 5 + 32  # rule written by a human


X = np.array([[-10], [0], [10], [20], [30]])  # features must be 2D
y = rule_based(X).ravel()                     # targets must be 1D

model = LinearRegression().fit(X, y)          # fit() learns slope and intercept

print(f"Learned slope: {model.coef_[0]:.2f}")
print(f"Learned intercept: {model.intercept_:.2f}")
print(f"Rule: {rule_based(100):.1f}  Model: {model.predict([[100]])[0]:.1f}")
# The data has no noise, so the model recovers the rule. Real data is noisy.

# Expected Output:
# Learned slope: 1.80
# Learned intercept: 32.00
# Rule: 212.0  Model: 212.0
