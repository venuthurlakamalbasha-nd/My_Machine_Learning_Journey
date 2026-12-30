"""
Scikit-learn end to end

Definition:
CSV to saved model using Pipeline and ColumnTransformer.

Purpose:
Demonstrate the core API.
"""
import pickle
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

root = Path(__file__).resolve().parents[2]
df = pd.read_csv(root / "datasets" / "students.csv").drop_duplicates()
df.loc[df["hours"] > 24, "hours"] = np.nan
X = df[["hours", "attendance", "interest"]]
encoder = LabelEncoder()                 # for the target only
y = encoder.fit_transform(df["passed"])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)

prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(), StandardScaler()), ["hours", "attendance"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["interest"])])
pipe = make_pipeline(prep, LogisticRegression()).fit(X_tr, y_tr)
print("Classes:", encoder.classes_.tolist())
print(f"Test accuracy: {pipe.score(X_te, y_te):.3f}")
print("First probabilities:", pipe.predict_proba(X_te)[:2].round(3).tolist())

out = root / "outputs"
out.mkdir(exist_ok=True)
joblib.dump(pipe, out / "api.joblib")
with open(out / "api.pkl", "wb") as f:
    pickle.dump(pipe, f)
print("Same predictions after loading:", bool((joblib.load(out / "api.joblib").predict(X_te) == pipe.predict(X_te)).all()))

# Expected Output:
# Classes: ['No', 'Yes']
# Test accuracy: 0.933
# First probabilities: [[0.921, 0.079], [0.042, 0.958]]
# Same predictions after loading: True
