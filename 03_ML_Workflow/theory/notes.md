# The ML Workflow

**Definition:** the repeatable steps that turn a question into a working model.
**Why:** it prevents wasted work and misleading results. **Used in:** every ML project.

| Step | What you do | Project example (pass prediction) |
|---|---|---|
| Understand problem | Define target and success metric | Predict pass; use F1 |
| Collect and load | Get data, `read_csv` | `students.csv` |
| Explore | shape, types, missing values | 61 rows, 5 columns |
| Clean | duplicates, bad values | drop duplicate, fix city text |
| Split | hold out test data | 75/25, stratified |
| Preprocess | impute, scale, encode | fitted on training data only |
| Feature engineering and selection | create or keep useful columns | study hours, attendance |
| Select and train model | `fit` | logistic regression |
| Predict and evaluate | `predict`, metrics | accuracy, F1 |
| Optimise | tune with cross-validation | choose `C` |
| Save and load | `joblib` | reuse without retraining |

## Flow
`raw data → safe cleaning → split → pipeline.fit(train) → evaluate(test) → save`

## Formula
`Accuracy = correct predictions / all predictions`. F1 is covered in the interview questions.

## Data leakage
Leakage means test information reaches training, so scores look better than reality.
Split before fitting imputers, scalers or encoders. A `Pipeline` does this safely.

## Common mistakes
Scaling before splitting, tuning on the test set, no baseline, forgetting to save preprocessing with the model.

## Interview questions
1. **Why split?** To estimate performance on unseen data.
2. **What is a pipeline?** Preprocessing and model chained into one object.
3. **What is a baseline?** A very simple model that yours must beat.
4. **Why save the whole pipeline?** New data needs identical preprocessing.
5. **What happens after deployment?** Monitor performance and data changes, then retrain.

## Practice exercises
1. Change `test_size` to 0.2 and compare results.
2. Add the `interest` column using ordinal encoding.
3. Replace logistic regression with a decision tree.
4. Predict for your own values using the saved model.
5. Write the problem statement and metric for a spam filter.

Only load `joblib`/`pickle` files you trust: loading can run arbitrary code.
