"""
Program: Mixed-type preprocessing

Problem: Scale numbers and encode text in one step.
Concept: ColumnTransformer.  Difficulty: Intermediate
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.DataFrame({"age": [22, 30, 38], "city": ["Pune", "Delhi", "Pune"]})
prep = ColumnTransformer(
    [("num", StandardScaler(), ["age"]),
     ("cat", OneHotEncoder(sparse_output=False), ["city"])])

result = prep.fit_transform(df)
print(prep.get_feature_names_out().tolist())
print(result.round(2))

# Expected Output:
# ['num__age', 'cat__city_Delhi', 'cat__city_Pune']
# [[-1.22  0.    1.  ]
#  [ 0.    1.    0.  ]
#  [ 1.22  0.    1.  ]]
