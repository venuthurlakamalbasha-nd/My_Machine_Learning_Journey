"""
Example: Feature scaling

Definition: Bringing numeric features to comparable ranges.
Purpose: See how three scalers treat an outlier.
"""
import numpy as np
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

X = np.array([[10], [20], [30], [40], [200]], dtype=float)  # 200 is an outlier

for scaler in [MinMaxScaler(), StandardScaler(), RobustScaler()]:
    values = scaler.fit_transform(X).ravel().round(2)
    print(f"{type(scaler).__name__:15}", values.tolist())

# Expected Output:
# MinMaxScaler    [0.0, 0.05, 0.11, 0.16, 1.0]
# StandardScaler  [-0.71, -0.57, -0.42, -0.28, 1.98]
# RobustScaler    [-1.0, -0.5, 0.0, 0.5, 8.5]
