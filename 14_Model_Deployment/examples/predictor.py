"""
Prediction helper

Definition:
Shared train and predict functions.

Purpose:
Keep model logic in one place.
"""
import math
from pathlib import Path
import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

PATH = Path(__file__).resolve().parents[2] / "outputs" / "iris.joblib"
NAMES = load_iris().target_names

def train():
    X, y = load_iris(return_X_y=True)
    PATH.parent.mkdir(exist_ok=True)
    joblib.dump(LogisticRegression(max_iter=1000).fit(X, y), PATH)

def predict(features):
    if len(features) != 4 or not all(math.isfinite(float(v)) and float(v) > 0 for v in features):
        raise ValueError("Send 4 positive numbers")
    if not PATH.exists():
        train()
    return str(NAMES[joblib.load(PATH).predict([features])[0]])
