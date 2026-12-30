# 12. Ensemble Learning

Combining several models into one predictor.

**Why use it:** To reduce error.

**Applications:** Tabular competitions, risk scoring.

## How it works
- **Bagging:** parallel models on bootstrap samples (Random Forest adds random features).
- **Boosting:** sequential models correcting errors (AdaBoost, Gradient Boosting, XGBoost).
- **Voting:** combine different models by majority or averaged probability.

## Formulas and intuition
Bagging mainly reduces variance; boosting mainly reduces bias. Soft voting averages probabilities.


## Common mistakes
- Assuming ensembles always win.
- Using too high a learning rate.
- Ignoring training cost.

## Interview questions
1. **Bagging vs boosting?** Parallel and independent vs sequential and corrective.
2. **Hard vs soft voting?** Majority labels vs average probabilities.

## Practice exercises
1. Switch to hard voting.
2. Vary n_estimators.
3. Add KNN to the voters.
