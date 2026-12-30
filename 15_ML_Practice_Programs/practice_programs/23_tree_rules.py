"""
Program 23: Print tree rules

Definition:
Concept: Explainability. Difficulty: Beginner.

Purpose:
Problem: Print tree rules.
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.tree import DecisionTreeClassifier, export_text
m = DecisionTreeClassifier(max_depth=2, random_state=42).fit(X_tr, y_tr)
print(export_text(m))
# Explanation: Shows the learned splits.

# Expected Output:
# |--- feature_2 <= 2.45
# |   |--- class: 0
# |--- feature_2 >  2.45
# |   |--- feature_2 <= 4.85
# |   |   |--- class: 1
# |   |--- feature_2 >  4.85
# |   |   |--- class: 2
