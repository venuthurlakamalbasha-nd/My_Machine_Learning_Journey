"""
Comparing ensembles

Definition:
Voting, bagging and boosting side by side.

Purpose:
Compare by cross-validation.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
lr = make_pipeline(StandardScaler(), LogisticRegression())
models = {
    "Single tree": DecisionTreeClassifier(random_state=42),
    "Bagging": BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "Voting": VotingClassifier([("lr", lr), ("nb", GaussianNB()),
                                ("rf", RandomForestClassifier(random_state=42))], voting="soft"),
}
for name, model in models.items():
    print(f"{name:18} {cross_val_score(model, X, y, cv=5).mean():.3f}")

# Expected Output:
# Single tree        0.917
# Bagging            0.958
# Random Forest      0.956
# AdaBoost           0.968
# Gradient Boosting  0.963
# Voting             0.953
