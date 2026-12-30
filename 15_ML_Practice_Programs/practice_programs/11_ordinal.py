"""
Program 11: Ordinal encode

Definition:
Concept: Encoding. Difficulty: Beginner.

Purpose:
Problem: Ordinal encode.
"""
from sklearn.preprocessing import OrdinalEncoder
e = OrdinalEncoder(categories=[['S','M','L']])
print(e.fit_transform([['L'],['S']]).ravel())
# Explanation: The order is supplied by you.

# Expected Output:
# [2. 0.]
