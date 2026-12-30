"""
Linear Regression

Definition:
Fits a straight line.

Purpose:
Roughly linear numeric targets. Dataset: scikit-learn diabetes (disease progression).
"""
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X, y = load_diabetes(return_X_y=True, as_frame=True)
X = X[["bmi"]]  # one feature: simple linear regression
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)          # learn from training data only

for name, data, target in [("Train", X_train, y_train), ("Test", X_test, y_test)]:
    pred = model.predict(data)
    print(f"{name}: MAE={mean_absolute_error(target, pred):.2f} R2={r2_score(target, pred):.3f}")

# Expected Output:
# Train: MAE=51.38 R2=0.366
# Test: MAE=52.26 R2=0.233
