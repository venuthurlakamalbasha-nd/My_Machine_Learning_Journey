"""
Practice template

Definition:
The standard fit and score pattern.

Purpose:
Starting point for your own programs.
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
print(round(DecisionTreeClassifier(random_state=42).fit(X_tr, y_tr).score(X_te, y_te), 3))

# Expected Output:
# 0.895
