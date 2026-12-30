"""
Program: Impute missing numbers

Problem: Fill test gaps using the training median.
Concept: SimpleImputer.  Difficulty: Beginner
"""
import numpy as np
from sklearn.impute import SimpleImputer

train = np.array([[1.0], [3.0], [np.nan], [100.0]])
test = np.array([[np.nan], [5.0]])

imputer = SimpleImputer(strategy="median").fit(train)
print("Median:", imputer.statistics_[0])
print("Test:", imputer.transform(test).ravel().tolist())

# Expected Output:
# Median: 3.0
# Test: [3.0, 5.0]
