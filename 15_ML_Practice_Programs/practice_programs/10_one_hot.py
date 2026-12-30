"""
Program 10: One-hot encode

Definition:
Concept: Encoding. Difficulty: Beginner.

Purpose:
Problem: One-hot encode.
"""
import numpy as np
import pandas as pd
df = pd.DataFrame({"age": [22, np.nan, 35, 35, 120], "city": ["Pune", "Delhi", None, None, "Pune"]})
print(pd.get_dummies(df['city'], dtype=int))
# Explanation: One column per category.

# Expected Output:
#    Delhi  Pune
# 0      0     1
# 1      1     0
# 2      0     0
# 3      0     0
# 4      0     1
