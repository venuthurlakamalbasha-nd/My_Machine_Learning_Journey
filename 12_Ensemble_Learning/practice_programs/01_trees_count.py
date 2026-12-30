"""
Number of trees

Definition:
Effect of ensemble size.

Purpose:
Use the out-of-bag score.
"""
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier

X, y = load_wine(return_X_y=True)
for n in [25, 100, 300]:
    rf = RandomForestClassifier(n_estimators=n, oob_score=True, random_state=42).fit(X, y)
    print(n, "OOB:", round(rf.oob_score_, 3))

# Expected Output:
# 25 OOB: 0.978
# 100 OOB: 0.983
# 300 OOB: 0.978
