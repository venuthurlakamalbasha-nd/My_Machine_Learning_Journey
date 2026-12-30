# 11. Hyperparameter Tuning

**Parameters** are learned (coefficients). **Hyperparameters** are chosen before training (depth, C, k).

**Why use it:** Good settings improve generalisation.

**Applications:** Any model before release.

## How it works
Define search space → cross-validate each candidate on training data → refit best → test once.

## Formulas and intuition
Grid size × folds = number of fits. 9 candidates × 5 folds = 45 fits, plus one refit.


## Common mistakes
- Tuning on the test set.
- Preprocessing outside the pipeline.
- Huge grids with little benefit.

## Interview questions
1. **Grid vs random search?** All combinations vs a sample of them.
2. **What is nested CV?** An outer loop that estimates the performance of the whole tuning process.

## Practice exercises
1. Add a third parameter.
2. Change scoring to recall.
3. Try nested cross-validation.
