"""
Program 26: Predict probabilities

Definition:
Concept: predict_proba. Difficulty: Beginner.

Purpose:
Problem: Predict probabilities.
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.linear_model import LogisticRegression
m = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
print(m.predict_proba(X_te[:2]).round(3))
# Explanation: Each row sums to 1.

# Expected Output:
# [[0.987 0.013 0.   ]
#  [0.006 0.662 0.333]]
