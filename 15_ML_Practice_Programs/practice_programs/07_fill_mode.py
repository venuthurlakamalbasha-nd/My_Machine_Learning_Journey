"""
Program 07: Fill category gaps

Definition:
Concept: Imputation. Difficulty: Beginner.

Purpose:
Problem: Fill category gaps.
"""
import numpy as np
import pandas as pd
df = pd.DataFrame({"age": [22, np.nan, 35, 35, 120], "city": ["Pune", "Delhi", None, None, "Pune"]})
df['city'] = df['city'].fillna(df['city'].mode()[0])
print(df['city'].tolist())
# Explanation: mode gives the most frequent value.

# Expected Output:
# ['Pune', 'Delhi', 'Pune', 'Pune', 'Pune']
