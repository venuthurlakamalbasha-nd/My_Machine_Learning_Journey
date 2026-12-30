"""
Program 08: Remove duplicate rows

Definition:
Concept: Cleaning. Difficulty: Beginner.

Purpose:
Problem: Remove duplicate rows.
"""
import numpy as np
import pandas as pd
df = pd.DataFrame({"age": [22, np.nan, 35, 35, 120], "city": ["Pune", "Delhi", None, None, "Pune"]})
print(len(df), '->', len(df.drop_duplicates()))
# Explanation: Only identical rows are removed.

# Expected Output:
# 5 -> 4
