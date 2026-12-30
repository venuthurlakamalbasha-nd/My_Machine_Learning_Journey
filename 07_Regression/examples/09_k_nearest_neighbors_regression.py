"""
K-Nearest Neighbors Regression

Definition:
Averages nearby targets.

Purpose:
Small data with local patterns. Dataset: scikit-learn diabetes (disease progression).
"""
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True, as_frame=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=15))
model.fit(X_train, y_train)          # learn from training data only

for name, data, target in [("Train", X_train, y_train), ("Test", X_test, y_test)]:
    pred = model.predict(data)
    print(f"{name}: MAE={mean_absolute_error(target, pred):.2f} R2={r2_score(target, pred):.3f}")

# Expected Output:
# Train: MAE=44.03 R2=0.501
# Test: MAE=45.32 R2=0.424
