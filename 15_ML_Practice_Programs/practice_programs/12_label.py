"""
Program 12: Encode a target

Definition:
Concept: Encoding. Difficulty: Beginner.

Purpose:
Problem: Encode a target.
"""
from sklearn.preprocessing import LabelEncoder
e = LabelEncoder()
y = e.fit_transform(['cat','dog','cat'])
print(y, e.inverse_transform(y))
# Explanation: LabelEncoder is for targets.

# Expected Output:
# [0 1 0] ['cat' 'dog' 'cat']
