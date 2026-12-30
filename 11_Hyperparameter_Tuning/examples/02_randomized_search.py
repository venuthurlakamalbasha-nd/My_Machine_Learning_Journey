"""
RandomizedSearchCV

Definition:
Automated hyperparameter search.

Purpose:
Tune an SVM.
"""
from scipy.stats import loguniform
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
pipe = make_pipeline(StandardScaler(), SVC())
search = RandomizedSearchCV(pipe, {"svc__C": loguniform(1e-2, 1e2), "svc__gamma": loguniform(1e-4, 1)}, n_iter=15, cv=5, random_state=42)
search.fit(X_tr, y_tr)
print("Best:", {k: (v if isinstance(v, str) else round(float(v), 4)) for k, v in search.best_params_.items()})
print(f"CV={search.best_score_:.3f} Test={search.score(X_te, y_te):.3f}")

# Expected Output:
# Best: {'svc__C': 21.3683, 'svc__gamma': 0.0007}
# CV=0.974 Test=0.979
