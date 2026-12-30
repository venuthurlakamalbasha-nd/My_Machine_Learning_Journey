"""
Example: Semi-Supervised Learning (self-training)

Definition: Learning from a few labelled and many unlabelled rows.
Purpose: Compare with a model that uses only the labelled rows.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import SelfTrainingClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

rng = np.random.default_rng(42)
labelled = rng.random(len(y_train)) < 0.10
y_partial = np.where(labelled, y_train, -1)   # -1 means "no label"

base = make_pipeline(StandardScaler(), LogisticRegression())
only_labelled = base.fit(X_train[labelled], y_train[labelled]).score(X_test, y_test)

semi = SelfTrainingClassifier(make_pipeline(StandardScaler(), LogisticRegression()))
semi.fit(X_train, y_partial)

print("Labelled rows:", int(labelled.sum()), "of", len(y_train))
print(f"Test accuracy, labelled only: {only_labelled:.3f}")
print(f"Test accuracy, self-training: {semi.score(X_test, y_test):.3f}")
# Self-training does not always help. Always compare with the baseline.

# Expected Output:
# Labelled rows: 39 of 426
# Test accuracy, labelled only: 0.951
# Test accuracy, self-training: 0.951
