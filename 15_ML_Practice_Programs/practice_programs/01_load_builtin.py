"""
Program 01: Load a built-in dataset

Definition:
Concept: Datasets. Difficulty: Beginner.

Purpose:
Problem: Load a built-in dataset.
"""
from sklearn.datasets import load_wine
d = load_wine(as_frame=True)
print(d.data.shape, d.target_names.tolist())
# Explanation: as_frame gives pandas objects.

# Expected Output:
# (178, 13) ['class_0', 'class_1', 'class_2']
