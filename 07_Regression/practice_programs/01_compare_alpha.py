"""
Effect of alpha

Definition:
Regularisation strength.

Purpose:
Count zeroed Lasso coefficients.
"""
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso

X, y = load_diabetes(return_X_y=True)
for alpha in [0.01, 0.1, 1.0]:
    model = Lasso(alpha=alpha, max_iter=10000).fit(X, y)
    print(f"alpha={alpha}: zero coefficients = {(model.coef_ == 0).sum()}")

# Expected Output:
# alpha=0.01: zero coefficients = 0
# alpha=0.1: zero coefficients = 3
# alpha=1.0: zero coefficients = 7
