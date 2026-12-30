"""
Program: First classifier

Problem: Predict the species of an iris flower from four measurements.
Concept: Supervised classification.  Difficulty: Beginner
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

X, y = load_iris(return_X_y=True)

# Hold back 20% for testing; stratify keeps class proportions equal
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
print(f"Train accuracy: {model.score(X_train, y_train):.3f}")
print(f"Test accuracy:  {model.score(X_test, y_test):.3f}")
# Explanation: the model votes using the 5 closest training flowers.

# Expected Output:
# Train accuracy: 0.967
# Test accuracy:  1.000
