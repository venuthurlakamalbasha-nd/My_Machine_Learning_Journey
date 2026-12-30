"""
Decision threshold

Definition:
Probability cut-off for a class.

Purpose:
See the precision-recall trade-off.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y  # make malignant the positive class
X_tr, X_val, y_tr, y_val = train_test_split(X, y, stratify=y, random_state=42)
prob = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_tr, y_tr).predict_proba(X_val)[:, 1]
for t in [0.2, 0.5, 0.8]:
    pred = prob >= t
    print(f"threshold={t}: precision={precision_score(y_val, pred):.3f} recall={recall_score(y_val, pred):.3f}")

# Expected Output:
# threshold=0.2: precision=0.944 recall=0.962
# threshold=0.5: precision=0.980 recall=0.925
# threshold=0.8: precision=1.000 recall=0.868
