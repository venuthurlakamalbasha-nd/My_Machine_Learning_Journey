"""
Project: Student pass prediction, end to end

Definition: A complete ML workflow from CSV to saved model.
Purpose: Show cleaning, leakage-free preprocessing, training,
evaluation, tuning, saving and loading. Data is SYNTHETIC.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]

# 1. Load and apply cleaning that learns nothing from the data
df = pd.read_csv(ROOT / "datasets" / "students.csv").drop_duplicates()
df["city"] = df["city"].str.strip().str.title()
df.loc[df["hours"] > 24, "hours"] = np.nan   # impossible value

X = df[["hours", "attendance", "city"]]
y = (df["passed"] == "Yes").astype(int)

# 2. Split BEFORE imputing or scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# 3. Preprocessing and model in one pipeline
numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
prep = ColumnTransformer([
    ("num", numeric, ["hours", "attendance"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["city"])])
pipe = Pipeline([("prep", prep), ("model", LogisticRegression())])

# 4. Tune with cross-validation on training data only
search = GridSearchCV(pipe, {"model__C": [0.1, 1, 10]}, cv=5, scoring="f1")
search.fit(X_train, y_train)

# 5. Evaluate once on the test set, next to a baseline
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print("Best parameters:", search.best_params_)
print(f"Baseline test accuracy: {accuracy_score(y_test, baseline.predict(X_test)):.3f}")
print(f"Train accuracy: {accuracy_score(y_train, search.predict(X_train)):.3f}")
print(f"Test accuracy:  {accuracy_score(y_test, search.predict(X_test)):.3f}")
print(f"Test F1:        {f1_score(y_test, search.predict(X_test)):.3f}")

# 6. Save and load
out = ROOT / "outputs"
out.mkdir(exist_ok=True)
joblib.dump(search.best_estimator_, out / "pass_model.joblib")
loaded = joblib.load(out / "pass_model.joblib")
new = pd.DataFrame({"hours": [6.0], "attendance": [85], "city": ["Pune"]})
print("New student passes?", "Yes" if loaded.predict(new)[0] else "No")
# The test set is tiny, so these scores are unstable.

# Expected Output:
# Best parameters: {'model__C': 10}
# Baseline test accuracy: 0.533
# Train accuracy: 0.956
# Test accuracy:  0.933
# Test F1:        0.941
# New student passes? Yes
