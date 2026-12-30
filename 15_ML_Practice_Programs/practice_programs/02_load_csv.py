"""
Program 02: Load a CSV from text

Definition:
Concept: read_csv. Difficulty: Beginner.

Purpose:
Problem: Load a CSV from text.
"""
from io import StringIO
import pandas as pd
df = pd.read_csv(StringIO("a,b\n1,2\n3,4"))
print(df)
# Explanation: StringIO stands in for a file.

# Expected Output:
#    a  b
# 0  1  2
# 1  3  4
