"""
K-Nearest Neighbors

Definition:
Votes among neighbours.

Purpose:
Small data. Dataset: breast cancer (0=malignant, 1=benign). Educational only.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))
model.fit(X_train, y_train)
pred = model.predict(X_test)

print(f"Train accuracy: {accuracy_score(y_train, model.predict(X_train)):.3f}")
print(f"Test accuracy:  {accuracy_score(y_test, pred):.3f}")
print(classification_report(y_test, pred, digits=3))

# Expected Output:
# Train accuracy: 0.976
# Test accuracy:  0.974
#               precision    recall  f1-score   support
#
#            0      1.000     0.929     0.963        42
#            1      0.960     1.000     0.980        72
#
#     accuracy                          0.974       114
#    macro avg      0.980     0.964     0.971       114
# weighted avg      0.975     0.974     0.973       114
