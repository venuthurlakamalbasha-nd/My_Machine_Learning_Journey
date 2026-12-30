"""
Program 09: Flag impossible ages

Definition:
Concept: Validation. Difficulty: Beginner.

Purpose:
Problem: Flag impossible ages.
"""
import numpy as np
import pandas as pd
df = pd.DataFrame({"age": [22, np.nan, 35, 35, 120], "city": ["Pune", "Delhi", None, None, "Pune"]})
print(df[df['age'] > 100])
# Explanation: Domain rules catch bad entries.

# Expected Output:
#      age  city
# 4  120.0  Pune
