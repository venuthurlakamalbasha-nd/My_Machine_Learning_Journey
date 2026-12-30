"""
Program 14: Standardise

Definition:
Concept: Scaling. Difficulty: Beginner.

Purpose:
Problem: Standardise.
"""
from sklearn.preprocessing import StandardScaler
print(StandardScaler().fit_transform([[2],[4],[6]]).ravel().round(3))
# Explanation: Mean 0 and std 1.

# Expected Output:
# [-1.225  0.     1.225]
