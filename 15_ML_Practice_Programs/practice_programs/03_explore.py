"""
Program 03: Inspect shape and types

Definition:
Concept: EDA. Difficulty: Beginner.

Purpose:
Problem: Inspect shape and types.
"""
import numpy as np
import pandas as pd
df = pd.DataFrame({"age": [22, np.nan, 35, 35, 120], "city": ["Pune", "Delhi", None, None, "Pune"]})
print(df.shape)
print(df.dtypes)
# Explanation: dtypes shows how columns are stored.

# Expected Output:
# (5, 2)
# age     float64
# city        str
# dtype: object
