"""
Program: Compare two models with cross-validation

Problem: Which classifies wine better?
Concept: Model selection.  Difficulty: Intermediate
"""
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

X, y = load_wine(return_X_y=True)
models = {"Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression()),
          "Decision Tree": DecisionTreeClassifier(random_state=42)}

for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5)  # 5 train/validate rounds
    print(f"{name}: {scores.mean():.3f} +/- {scores.std():.3f}")

# Expected Output:
# Logistic Regression: 0.983 +/- 0.014
# Decision Tree: 0.865 +/- 0.044
