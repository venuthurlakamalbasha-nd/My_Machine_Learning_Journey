"""
Feature selection and importance

Definition:
Keeping useful inputs.

Purpose:
Compare selection methods without leakage.
"""
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, _, y_train, _ = train_test_split(X, y, stratify=y, random_state=42)

upper = X_train.corr().abs()
drop = [c for i, c in enumerate(upper.columns) if (upper.iloc[:i, i] > 0.95).any()]
print("Highly correlated columns to consider dropping:", len(drop))

for k in [5, 15, 30]:
    pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k), LogisticRegression())
    print(f"k={k}: CV accuracy {cross_val_score(pipe, X_train, y_train, cv=5).mean():.3f}")

rf = RandomForestClassifier(random_state=42).fit(X_train, y_train)
print(pd.Series(rf.feature_importances_, index=X.columns).nlargest(3).round(3))

# Expected Output:
# Highly correlated columns to consider dropping: 7
# k=5: CV accuracy 0.944
# k=15: CV accuracy 0.951
# k=30: CV accuracy 0.969
# worst area              0.150
# worst concave points    0.127
# mean concave points     0.105
# dtype: float64
