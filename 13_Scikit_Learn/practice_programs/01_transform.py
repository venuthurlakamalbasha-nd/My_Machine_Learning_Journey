"""
fit_transform and transform

Definition:
Learning versus applying.

Purpose:
Scale two arrays.
"""
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
print(scaler.fit_transform([[1], [3]]).ravel().tolist())
print(scaler.transform([[5]]).ravel().tolist())

# Expected Output:
# [-1.0, 1.0]
# [3.0]
