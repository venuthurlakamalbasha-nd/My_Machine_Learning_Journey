"""
Program 32: Grid search

Definition:
Concept: Tuning. Difficulty: Intermediate.

Purpose:
Problem: Grid search.
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
g = GridSearchCV(KNeighborsClassifier(), {'n_neighbors':[3,5,7]}, cv=5).fit(X_tr, y_tr)
print(g.best_params_, round(g.best_score_, 3))
# Explanation: Test data is untouched.

# Expected Output:
# {'n_neighbors': 7} 0.964
