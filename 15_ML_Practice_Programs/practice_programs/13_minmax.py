"""
Program 13: Min-max scale

Definition:
Concept: Scaling. Difficulty: Beginner.

Purpose:
Problem: Min-max scale.
"""
from sklearn.preprocessing import MinMaxScaler
print(MinMaxScaler().fit_transform([[2],[4],[6]]).ravel())
# Explanation: Maps training range to 0-1.

# Expected Output:
# [0.  0.5 1. ]
