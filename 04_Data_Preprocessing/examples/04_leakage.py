"""
Example: Avoiding data leakage

Definition: Leakage is test information influencing training.
Purpose: Fit the scaler on training data only.
"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = np.arange(1, 11, dtype=float).reshape(-1, 1)
X_train, X_test = train_test_split(X, test_size=0.3, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # learns mean and std
X_test_scaled = scaler.transform(X_test)        # only applies them

print(f"Mean of all data:      {X.mean():.3f}")
print(f"Mean learned by scaler: {scaler.mean_[0]:.3f}")
print(f"Scaled train mean is zero: {np.isclose(X_train_scaled.mean(), 0)}")
print("Scaled test:", X_test_scaled.ravel().round(2).tolist())

# Expected Output:
# Mean of all data:      5.500
# Mean learned by scaler: 5.429
# Scaled train mean is zero: True
# Scaled test: [1.24, -1.19, 0.2]
