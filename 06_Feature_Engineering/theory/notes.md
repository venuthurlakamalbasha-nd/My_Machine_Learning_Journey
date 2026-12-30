# 06. Feature Engineering

Creating, transforming and selecting input columns so patterns are easier to learn.

**Why use it:** Good features often help more than a complex model.

**Applications:** Date patterns in sales, ratios in finance, text counts.

## How it works
Understand data → create → transform → select (inside the training folds) → validate.

## Formulas and intuition
`log1p(x) = ln(1 + x)` compresses long right tails. **Creation** builds new columns; **extraction** (PCA) builds new axes; **selection** keeps a subset. Tree importance = how much a feature reduced impurity.


## Common mistakes
- Selecting features using the full dataset.
- Creating a feature from the target.
- Trusting impurity importance for high-cardinality columns.

## Interview questions
1. **Extraction vs selection?** New combined features vs a subset of originals.
2. **Why log transform?** To reduce right skew.
3. **How to remove irrelevant features?** Drop IDs and constants, then test others by cross-validation.

## Practice exercises
1. Add a ratio feature.
2. Encode month with sine and cosine.
3. Compare k=5 and k=15.
