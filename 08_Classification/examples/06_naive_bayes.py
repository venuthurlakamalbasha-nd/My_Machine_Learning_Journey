"""
Naive Bayes

Definition:
Uses Bayes' rule assuming independence.

Purpose:
Text and fast baselines. Dataset: breast cancer (0=malignant, 1=benign). Educational only.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = GaussianNB()
model.fit(X_train, y_train)
pred = model.predict(X_test)

print(f"Train accuracy: {accuracy_score(y_train, model.predict(X_train)):.3f}")
print(f"Test accuracy:  {accuracy_score(y_test, pred):.3f}")
print(classification_report(y_test, pred, digits=3))

# Expected Output:
# Train accuracy: 0.941
# Test accuracy:  0.939
#               precision    recall  f1-score   support
#
#            0      0.927     0.905     0.916        42
#            1      0.945     0.958     0.952        72
#
#     accuracy                          0.939       114
#    macro avg      0.936     0.932     0.934       114
# weighted avg      0.938     0.939     0.938       114
