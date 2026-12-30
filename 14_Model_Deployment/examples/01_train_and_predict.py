"""
Train, save and predict

Definition:
A reusable prediction function.

Purpose:
Create the model used by the apps.
"""
from predictor import predict, train

train()
print(predict([5.1, 3.5, 1.4, 0.2]))
print(predict([6.7, 3.0, 5.2, 2.3]))

# Expected Output:
# setosa
# virginica
