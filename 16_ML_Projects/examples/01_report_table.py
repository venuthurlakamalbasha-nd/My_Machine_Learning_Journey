"""
Result table

Definition:
Presenting model comparisons.

Purpose:
Format cross-validation results.
"""
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

X, y = load_wine(return_X_y=True)
s = cross_val_score(RandomForestClassifier(random_state=42), X, y, cv=5)
print(f"| Random Forest | {s.mean():.3f} | {s.std():.3f} |")

# Expected Output:
# | Random Forest | 0.972 | 0.018 |
