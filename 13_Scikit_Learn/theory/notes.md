# 13. Scikit-learn

The main Python library for classical ML, with a consistent API.

**Why use it:** Same methods across models.

**Applications:** Preprocessing, modelling, evaluation.

## How it works
Estimator: `fit`. Transformer: `transform`, `fit_transform`. Predictor: `predict`, sometimes `predict_proba`.

## Formulas and intuition
`fit` learns; `transform` applies; `fit_transform` does both, on training data only.


## Common mistakes
- fit_transform on test data.
- Using LabelEncoder for input features.
- Loading untrusted pickle files.

## Interview questions
1. **joblib vs pickle?** Both serialise objects; joblib is convenient for large arrays. Neither is safe with untrusted files.
2. **Why record versions?** A saved model may not load correctly in another version.

## Practice exercises
1. Add a model to the pipeline example.
2. Load your own CSV.
3. Inspect pipe.named_steps.
