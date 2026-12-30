"""
Program 31: Class weights

Definition:
Concept: Imbalance. Difficulty: Intermediate.

Purpose:
Problem: Class weights.
"""
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split
X, y = make_classification(n_samples=1000, weights=[0.9], random_state=42)
a, b, c, d = train_test_split(X, y, stratify=y, random_state=42)
for w in [None, 'balanced']:
    print(w, round(recall_score(d, LogisticRegression(class_weight=w).fit(a, c).predict(b)), 3))
# Explanation: Weights raise the cost of rare-class mistakes.

# Expected Output:
# None 0.52
# balanced 0.8
