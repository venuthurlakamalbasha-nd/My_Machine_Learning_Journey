"""
Program 06: Fill numeric gaps

Definition:
Concept: Imputation. Difficulty: Beginner.

Purpose:
Problem: Fill numeric gaps.
"""
import numpy as np
import pandas as pd
df = pd.DataFrame({"age": [22, np.nan, 35, 35, 120], "city": ["Pune", "Delhi", None, None, "Pune"]})
df['age'] = df['age'].fillna(df['age'].median())
print(df['age'].tolist())
# Explanation: The median resists extreme values.

# Expected Output:
# [22.0, 35.0, 35.0, 35.0, 120.0]
