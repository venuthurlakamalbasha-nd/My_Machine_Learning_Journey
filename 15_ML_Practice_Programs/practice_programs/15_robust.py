"""
Program 15: Robust scale

Definition:
Concept: Scaling. Difficulty: Beginner.

Purpose:
Problem: Robust scale.
"""
from sklearn.preprocessing import RobustScaler
print(RobustScaler().fit_transform([[1],[2],[3],[100]]).ravel().round(2))
# Explanation: Uses median and IQR.

# Expected Output:
# [-0.06 -0.02  0.02  3.82]
