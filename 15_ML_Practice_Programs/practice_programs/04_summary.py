"""
Program 04: Summarise numbers

Definition:
Concept: Statistics. Difficulty: Beginner.

Purpose:
Problem: Summarise numbers.
"""
import numpy as np
import pandas as pd
df = pd.DataFrame({"age": [22, np.nan, 35, 35, 120], "city": ["Pune", "Delhi", None, None, "Pune"]})
print(df['age'].describe().round(2))
# Explanation: describe reports count, spread and quartiles.

# Expected Output:
# count      4.00
# mean      53.00
# std       45.09
# min       22.00
# 25%       31.75
# 50%       35.00
# 75%       56.25
# max      120.00
# Name: age, dtype: float64
