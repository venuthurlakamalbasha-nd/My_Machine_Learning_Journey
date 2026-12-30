"""
Program 27: Confusion matrix

Definition:
Concept: Metrics. Difficulty: Beginner.

Purpose:
Problem: Confusion matrix.
"""
from sklearn.metrics import confusion_matrix
print(confusion_matrix([0,0,1,1,1], [0,1,1,1,0]))
# Explanation: Rows are actual, columns predicted.

# Expected Output:
# [[1 1]
#  [1 2]]
