# 07. Regression

Supervised learning that predicts continuous numbers.

**Why use it:** To estimate quantities.

**Applications:** Prices, demand, delivery time.

## How it works
Split → fit on train → predict test → compare errors.

## Formulas and intuition
See each algorithm below. MAE and R² are defined in module 10.

## Linear Regression
**Definition:** Fits a straight line.

**Purpose / when to use:** Roughly linear numeric targets.

**Working:** Find coefficients with least squared error.

**Intuition:** y = b0 + b1x

**Key parameters:** fit_intercept

**Advantages:** Simple, explainable

**Disadvantages:** Sensitive to outliers

**Interview:** What is a residual? Actual minus predicted.

## Multiple Linear Regression
**Definition:** Linear regression with many features.

**Purpose / when to use:** Several inputs affect a number.

**Working:** Fit one coefficient per feature.

**Intuition:** y = b0 + b1x1 + ... + bnxn

**Key parameters:** fit_intercept

**Advantages:** Explainable

**Disadvantages:** Correlated features make coefficients unstable

**Interview:** What does a coefficient mean? Change in y per unit of x, others fixed.

## Polynomial Regression
**Definition:** Linear model on powered features.

**Purpose / when to use:** Curved relationships.

**Working:** Expand features, then fit linearly.

**Intuition:** y = b0 + b1x + b2x²

**Key parameters:** degree

**Advantages:** Captures curves

**Disadvantages:** High degree overfits

**Interview:** Why still linear? It is linear in the coefficients.

## Ridge Regression
**Definition:** Linear regression with L2 penalty.

**Purpose / when to use:** Many correlated features.

**Working:** Shrink coefficients toward zero.

**Intuition:** error + α Σb²

**Key parameters:** alpha

**Advantages:** Stable

**Disadvantages:** Keeps all features; scale first

**Interview:** Effect of larger alpha? More shrinkage.

## Lasso Regression
**Definition:** Linear regression with L1 penalty.

**Purpose / when to use:** When some features may be useless.

**Working:** Shrinks and can zero coefficients.

**Intuition:** error + α Σ|b|

**Key parameters:** alpha, max_iter

**Advantages:** Selects features

**Disadvantages:** May pick one of correlated features arbitrarily

**Interview:** Ridge vs Lasso? Lasso can make coefficients exactly zero.

## Decision Tree Regression
**Definition:** Predicts using if-else splits.

**Purpose / when to use:** Nonlinear data.

**Working:** Split to reduce squared error; predict leaf mean.

**Intuition:** leaf value = mean of targets

**Key parameters:** max_depth, min_samples_leaf

**Advantages:** Explainable, no scaling

**Disadvantages:** Overfits; cannot extrapolate

**Interview:** How to limit overfitting? Limit depth or leaf size.

## Random Forest Regression
**Definition:** Average of many trees.

**Purpose / when to use:** Strong general baseline.

**Working:** Train on bootstrap samples with random features.

**Intuition:** prediction = mean of tree outputs

**Key parameters:** n_estimators, max_features

**Advantages:** Accurate, stable

**Disadvantages:** Larger and less explainable

**Interview:** Why average? It reduces variance.

## Support Vector Regression
**Definition:** Fits a function with a tolerance tube.

**Purpose / when to use:** Small or medium nonlinear data.

**Working:** Errors inside epsilon are ignored.

**Intuition:** loss = max(0, |error| − ε)

**Key parameters:** C, epsilon, kernel

**Advantages:** Flexible

**Disadvantages:** Needs scaling; slow on big data

**Interview:** What is epsilon? Width of the no-penalty zone.

## K-Nearest Neighbors Regression
**Definition:** Averages nearby targets.

**Purpose / when to use:** Small data with local patterns.

**Working:** Find k closest rows.

**Intuition:** distance = sqrt(Σ(a−b)²)

**Key parameters:** n_neighbors, weights

**Advantages:** Simple

**Disadvantages:** Slow prediction; needs scaling

**Interview:** Small k effect? More variance.

## Common mistakes
- Using accuracy for regression.
- Forgetting scaling for SVR, KNN, Ridge and Lasso.
- Extrapolating far beyond the data.

## Interview questions
1. **What is R²?** Share of variance explained; it can be negative on test data.

## Practice exercises
1. Tune one parameter per algorithm with cross-validation.
2. Compare all nine on the same split.
3. Plot residuals for linear regression.
