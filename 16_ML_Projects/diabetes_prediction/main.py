"""
Diabetes Prediction (educational, NOT a diagnostic tool)

Definition:
Binary classification on public data.

Purpose:
Compare Logistic Regression, KNN and Random Forest.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CSV = Path(__file__).parent / "data.csv"
if CSV.exists():
    df = pd.read_csv(CSV)
else:
    df = fetch_openml("diabetes", version=1, as_frame=True).frame
    df.to_csv(CSV, index=False)

X = df.drop(columns="class")
y = (df["class"] == "tested_positive").astype(int)
for col in ["plas", "pres", "skin", "insu", "mass"]:
    X[col] = X[col].replace(0, np.nan)        # zero is impossible here: treat as missing
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
models = {"Logistic": LogisticRegression(), "KNN": KNeighborsClassifier(n_neighbors=15),
          "Forest": RandomForestClassifier(min_samples_leaf=3, random_state=42)}
pipes, scores = {}, {}
for name, m in models.items():
    pipes[name] = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
    scores[name] = cross_val_score(pipes[name], X_tr, y_tr, cv=5, scoring="roc_auc").mean()
    print(f"{name}: CV AUC={scores[name]:.3f}")
best = max(scores, key=scores.get)
model = pipes[best].fit(X_tr, y_tr)
print("Best:", best)
print(f"Train AUC={roc_auc_score(y_tr, model.predict_proba(X_tr)[:, 1]):.3f}")
print(f"Test AUC={roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]):.3f}")
print(classification_report(y_te, model.predict(X_te), digits=3))
print("Educational only. Not a medical diagnosis.")
