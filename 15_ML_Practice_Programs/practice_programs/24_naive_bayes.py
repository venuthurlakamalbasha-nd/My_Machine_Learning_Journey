"""
Program 24: Naive Bayes

Definition:
Concept: Classification. Difficulty: Beginner.

Purpose:
Problem: Naive Bayes.
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.naive_bayes import GaussianNB
print(round(GaussianNB().fit(X_tr, y_tr).score(X_te, y_te), 3))
# Explanation: Uses class likelihoods.

# Expected Output:
# 0.921
