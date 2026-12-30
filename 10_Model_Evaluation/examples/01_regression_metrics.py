"""
Regression metrics

Definition:
Numbers describing prediction error.

Purpose:
Compute them on a test set.
"""
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=42)
pred = LinearRegression().fit(X_tr, y_tr).predict(X_te)
r2 = r2_score(y_te, pred)
n, p = X_te.shape
print(f"MAE={mean_absolute_error(y_te, pred):.2f} MSE={mean_squared_error(y_te, pred):.2f}")
print(f"RMSE={root_mean_squared_error(y_te, pred):.2f} R2={r2:.3f}")
print(f"Adjusted R2={1 - (1 - r2) * (n - 1) / (n - p - 1):.3f}")

# Expected Output:
# MAE=41.55 MSE=2848.31
# RMSE=53.37 R2=0.485
# Adjusted R2=0.433
