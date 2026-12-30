"""
Random Forest Classifier

Definition:
Many trees voting.

Purpose:
Tabular data. Dataset: breast cancer (0=malignant, 1=benign). Educational only.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print(f"Train accuracy: {accuracy_score(y_train, model.predict(X_train)):.3f}")
print(f"Test accuracy:  {accuracy_score(y_test, pred):.3f}")
print(classification_report(y_test, pred, digits=3))

# Expected Output:
# Train accuracy: 1.000
# Test accuracy:  0.956
#               precision    recall  f1-score   support
#
#            0      0.951     0.929     0.940        42
#            1      0.959     0.972     0.966        72
#
#     accuracy                          0.956       114
#    macro avg      0.955     0.950     0.953       114
# weighted avg      0.956     0.956     0.956       114
