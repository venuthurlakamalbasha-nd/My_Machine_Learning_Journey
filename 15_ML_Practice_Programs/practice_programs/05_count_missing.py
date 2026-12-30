"""
Program 05: Count missing values

Definition:
Concept: Data quality. Difficulty: Beginner.

Purpose:
Problem: Count missing values.
"""
import numpy as np
import pandas as pd
df = pd.DataFrame({"age": [22, np.nan, 35, 35, 120], "city": ["Pune", "Delhi", None, None, "Pune"]})
print(df.isna().sum())
# Explanation: isna marks missing cells.

# Expected Output:
# age     1
# city    2
# dtype: int64
