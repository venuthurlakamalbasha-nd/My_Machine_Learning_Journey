"""
Classification metrics

Definition:
Measures of class predictions.

Purpose:
Show matrix, AUC, log loss and ROC plot.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay, classification_report, confusion_matrix, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_tr, y_tr)
pred, prob = model.predict(X_te), model.predict_proba(X_te)[:, 1]
print(confusion_matrix(y_te, pred))
print(classification_report(y_te, pred, digits=3))
print(f"AUC={roc_auc_score(y_te, prob):.3f} LogLoss={log_loss(y_te, prob):.3f}")
RocCurveDisplay.from_predictions(y_te, prob)
out = Path(__file__).resolve().parents[2] / "outputs"
out.mkdir(exist_ok=True)
plt.savefig(out / "roc.png")

# Expected Output:
# [[52  1]
#  [ 1 89]]
#               precision    recall  f1-score   support
#
#            0      0.981     0.981     0.981        53
#            1      0.989     0.989     0.989        90
#
#     accuracy                          0.986       143
#    macro avg      0.985     0.985     0.985       143
# weighted avg      0.986     0.986     0.986       143
#
# AUC=0.998 LogLoss=0.068
