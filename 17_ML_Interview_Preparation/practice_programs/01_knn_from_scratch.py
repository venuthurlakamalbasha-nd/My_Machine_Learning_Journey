"""
Coding question: KNN

Definition:
Nearest neighbour voting.

Purpose:
Implement without scikit-learn.
"""
from collections import Counter
from math import dist

def knn(train, labels, point, k=3):
    nearest = sorted(range(len(train)), key=lambda i: dist(train[i], point))[:k]
    return Counter(labels[i] for i in nearest).most_common(1)[0][0]

print(knn([(1, 1), (1, 2), (8, 8), (9, 8), (2, 1)], ["a", "a", "b", "b", "a"], (8, 9)))

# Expected Output:
# b
