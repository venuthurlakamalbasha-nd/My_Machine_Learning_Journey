"""
Program 28: Precision, recall, F1

Definition:
Concept: Metrics. Difficulty: Beginner.

Purpose:
Problem: Precision, recall, F1.
"""
from sklearn.metrics import precision_recall_fscore_support
p, r, f, _ = precision_recall_fscore_support([0,0,1,1,1], [0,1,1,1,0], average='binary')
print(round(p,3), round(r,3), round(f,3))
# Explanation: average='binary' scores class 1.

# Expected Output:
# 0.667 0.667 0.667
