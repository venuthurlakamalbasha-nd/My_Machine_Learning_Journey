"""
Program 20: MAE and RMSE

Definition:
Concept: Metrics. Difficulty: Beginner.

Purpose:
Problem: MAE and RMSE.
"""
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
t, p = [3, 5, 7], [2, 5, 10]
print(round(mean_absolute_error(t, p), 3), round(root_mean_squared_error(t, p), 3))
# Explanation: RMSE punishes big errors more.

# Expected Output:
# 1.333 1.826
