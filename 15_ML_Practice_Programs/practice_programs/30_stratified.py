"""
Program 30: Stratified folds

Definition:
Concept: Validation. Difficulty: Intermediate.

Purpose:
Problem: Stratified folds.
"""
from sklearn.model_selection import StratifiedKFold
y = [0]*8 + [1]*2
for _, v in StratifiedKFold(n_splits=2).split(y, y):
    print([y[i] for i in v])
# Explanation: Each fold keeps the rare class.

# Expected Output:
# [0, 0, 0, 0, 1]
# [0, 0, 0, 0, 1]
