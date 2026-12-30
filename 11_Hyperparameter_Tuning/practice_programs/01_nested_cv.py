"""
Nested cross-validation

Definition:
Unbiased estimate of tuned performance.

Purpose:
Evaluate KNN tuning.
"""
from sklearn.datasets import load_wine
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
pipe = make_pipeline(StandardScaler(), KNeighborsClassifier())
inner = GridSearchCV(pipe, {"kneighborsclassifier__n_neighbors": [3, 5, 9, 15]}, cv=3)
print(f"Nested CV accuracy: {cross_val_score(inner, X, y, cv=5).mean():.3f}")

# Expected Output:
# Nested CV accuracy: 0.955
