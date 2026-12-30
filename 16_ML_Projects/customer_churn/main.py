"""
Customer Churn Prediction

Definition:
Binary classification.

Purpose:
Rank customers by churn risk. SYNTHETIC data.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).parent
rng = np.random.default_rng(42)
n = 1000
df = pd.DataFrame({"tenure": rng.integers(1, 72, n), "monthly": rng.uniform(20, 120, n).round(2),
                   "calls": rng.poisson(2, n), "contract": rng.choice(["monthly", "yearly"], n)})
z = -1 - 0.05 * df.tenure + 0.02 * df.monthly + 0.4 * df.calls + 1.2 * (df.contract == "monthly")
df["churn"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
df.loc[rng.choice(n, 25, replace=False), "monthly"] = np.nan
df = pd.concat([df, df.head(5)]).drop_duplicates()    # demonstrate duplicate removal
df.to_csv(HERE / "data.csv", index=False)
print("Shape:", df.shape, "Churn rate:", round(df.churn.mean(), 3))

X, y = df.drop(columns="churn"), df.churn
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["tenure", "monthly", "calls"]),
    ("cat", OneHotEncoder(), ["contract"])])
models = {"Logistic": LogisticRegression(class_weight="balanced"),
          "Tree": DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42),
          "Forest": RandomForestClassifier(min_samples_leaf=5, class_weight="balanced", random_state=42)}
scores = {}
for name, m in models.items():
    scores[name] = cross_val_score(make_pipeline(prep, m), X_tr, y_tr, cv=5, scoring="f1").mean()
    print(f"{name}: CV F1={scores[name]:.3f}")
best = max(scores, key=scores.get)
pipe = make_pipeline(prep, models[best]).fit(X_tr, y_tr)
print("Best:", best)
print("Train report:\n" + classification_report(y_tr, pipe.predict(X_tr), digits=3))
print("Test report:\n" + classification_report(y_te, pipe.predict(X_te), digits=3))
risk = X_te.assign(risk=pipe.predict_proba(X_te)[:, 1].round(3)).sort_values("risk", ascending=False)
print("Highest-risk customers:")
print(risk.head(5).to_string())

# Expected Output:
# Shape: (1000, 5) Churn rate: 0.529
# Logistic: CV F1=0.728
# Tree: CV F1=0.631
# Forest: CV F1=0.715
# Best: Logistic
# Train report:
#               precision    recall  f1-score   support
#
#            0      0.699     0.745     0.722       353
#            1      0.759     0.715     0.737       397
#
#     accuracy                          0.729       750
#    macro avg      0.729     0.730     0.729       750
# weighted avg      0.731     0.729     0.730       750
#
# Test report:
#               precision    recall  f1-score   support
#
#            0      0.782     0.729     0.754       118
#            1      0.771     0.818     0.794       132
#
#     accuracy                          0.776       250
#    macro avg      0.777     0.773     0.774       250
# weighted avg      0.776     0.776     0.775       250
#
# Highest-risk customers:
#      tenure  monthly  calls contract   risk
# 565      17   117.61      5  monthly  0.988
# 20       36   105.65      6  monthly  0.979
# 415      49   115.30      6  monthly  0.971
# 525      23    50.25      7  monthly  0.971
# 725       9   109.03      3  monthly  0.970
