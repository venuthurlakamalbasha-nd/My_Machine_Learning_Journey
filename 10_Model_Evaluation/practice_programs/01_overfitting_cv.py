"""
Overfitting and cross-validation

Definition:
Comparing train and validation scores.

Purpose:
See the effect of depth.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for depth in [1, 4, None]:
    s = cross_validate(DecisionTreeClassifier(max_depth=depth, random_state=42), X, y, cv=cv, return_train_score=True)
    print(f"depth={depth}: train={s['train_score'].mean():.3f} validation={s['test_score'].mean():.3f}")

# Expected Output:
# depth=1: train=0.925 validation=0.888
# depth=4: train=0.987 validation=0.923
# depth=None: train=1.000 validation=0.910
