"""
House Price Prediction

Definition:
Regression on tabular data.

Purpose:
Compare three models and save the best. SYNTHETIC data.
"""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).parent
rng = np.random.default_rng(42)
n = 500
df = pd.DataFrame({"area": rng.integers(500, 3000, n).astype(float), "bedrooms": rng.integers(1, 6, n),
                   "age": rng.integers(0, 40, n), "location": rng.choice(["A", "B", "C"], n)})
df["price"] = (df.area * 0.05 + df.bedrooms * 5 - df.age * 0.5
               + df.location.map({"A": 40, "B": 20, "C": 0}) + rng.normal(0, 8, n)).round(1)
df.loc[rng.choice(n, 20, replace=False), "area"] = np.nan
df.to_csv(HERE / "data.csv", index=False)

# EDA
print("Shape:", df.shape, "Missing:", int(df.isna().sum().sum()))
print(df[["area", "age", "price"]].describe().loc[["mean", "min", "max"]].round(1))

X, y = df.drop(columns="price"), df.price
X = X.assign(area_per_bedroom=X.area / X.bedrooms)   # feature engineering
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=42)
prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
     ["area", "bedrooms", "age", "area_per_bedroom"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["location"])])
models = {"Linear": LinearRegression(), "Tree": DecisionTreeRegressor(max_depth=6, random_state=42),
          "Forest": RandomForestRegressor(random_state=42)}
scores = {}
for name, m in models.items():
    scores[name] = cross_val_score(make_pipeline(prep, m), X_tr, y_tr, cv=5, scoring="r2").mean()
    print(f"{name}: CV R2={scores[name]:.3f}")
best = max(scores, key=scores.get)
pipe = make_pipeline(prep, models[best]).fit(X_tr, y_tr)
pred = pipe.predict(X_te)
print(f"Best: {best} | Train R2={pipe.score(X_tr, y_tr):.3f} | Test R2={r2_score(y_te, pred):.3f} MAE={mean_absolute_error(y_te, pred):.2f}")
print(pd.DataFrame({"actual": y_te[:3].values, "predicted": pred[:3].round(1)}))
joblib.dump(pipe, HERE / "best_model.joblib")
plt.scatter(y_te, pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.savefig(HERE / "predictions.png")

# Expected Output:
# Shape: (500, 5) Missing: 20
#         area   age  price
# mean  1752.4  19.8  113.7
# min    513.0   0.0    1.2
# max   2995.0  39.0  208.9
# Linear: CV R2=0.936
# Tree: CV R2=0.831
# Forest: CV R2=0.897
# Best: Linear | Train R2=0.940 | Test R2=0.944 MAE=7.59
#    actual  predicted
# 0   199.3      198.2
# 1    28.1       36.6
# 2   161.7      157.7
