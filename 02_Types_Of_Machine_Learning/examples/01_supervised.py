"""
Example: Supervised Learning (regression)

Definition: Learning from inputs with known answers.
Purpose: Predict marks from study hours (tiny made-up data).
"""
import numpy as np
from sklearn.linear_model import LinearRegression

hours = np.array([[1], [2], [3], [4], [5], [6]])
marks = np.array([35, 42, 50, 55, 65, 70])

model = LinearRegression().fit(hours, marks)
print(f"Predicted marks for 7 hours: {model.predict([[7]])[0]:.1f}")

# Expected Output:
# Predicted marks for 7 hours: 77.7
