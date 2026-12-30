"""
Example: Encoding categorical variables

Definition: Converting text categories into numbers.
Purpose: Compare Label, One-Hot and Ordinal encoding.
"""
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder

print("Label (target):", LabelEncoder().fit_transform(["No", "Yes", "Yes"]).tolist())

onehot = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
print("One-Hot:", onehot.fit_transform([["Delhi"], ["Pune"]]).tolist())
print("Unknown city:", onehot.transform([["Goa"]]).tolist())   # all zeros

ordinal = OrdinalEncoder(categories=[["Low", "Medium", "High"]])  # give the order
print("Ordinal:", ordinal.fit_transform([["High"], ["Low"], ["Medium"]]).ravel().tolist())

# Expected Output:
# Label (target): [0, 1, 1]
# One-Hot: [[1.0, 0.0], [0.0, 1.0]]
# Unknown city: [[0.0, 0.0]]
# Ordinal: [2.0, 0.0, 1.0]
