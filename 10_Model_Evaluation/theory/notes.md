# 10. Model Evaluation

Measuring how well a model works on unseen data.

**Why use it:** To compare models honestly.

**Applications:** Every supervised project.

## How it works
Choose metric → cross-validate on training data → select → test once.

## Formulas and intuition
| Metric | Formula / meaning |
|---|---|
| MAE | mean of \|y − ŷ\| |
| MSE | mean of (y − ŷ)² |
| RMSE | √MSE |
| R² | 1 − SS_res / SS_tot |
| Adjusted R² | 1 − (1 − R²)(n − 1)/(n − p − 1), n rows, p features |
| Accuracy | (TP + TN) / all |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | 2PR / (P + R) |
| Log loss | −mean[y ln p + (1−y) ln(1−p)] |
| ROC / AUC | true positive vs false positive rate across thresholds; AUC is ranking quality |

**Overfitting:** high train, much lower test score. **Underfitting:** both low. **Bias** is error from over-simple assumptions; **variance** is sensitivity to the training sample.
**K-Fold** rotates the validation part; **Stratified K-Fold** keeps class proportions.
**Class imbalance:** use precision, recall, F1, class weights; resample only training folds.


## Common mistakes
- Choosing models using test scores.
- Computing AUC from hard labels.
- Reporting only accuracy for rare events.

## Interview questions
1. **When favour recall?** When missing a positive is costly.
2. **When favour precision?** When false alarms are costly.
3. **Why cross-validate?** A single split can be lucky or unlucky.

## Practice exercises
1. Compute F1 by hand from a confusion matrix.
2. Compare 3, 5 and 10 folds.
3. Change tree depth to see over- and underfitting.
