# 08. Classification

Supervised learning that predicts categories.

**Why use it:** To make yes/no or multi-class decisions.

**Applications:** Spam, churn, defect detection.

## How it works
Stratified split → fit → predict labels or probabilities → evaluate.

## Formulas and intuition
See each algorithm below. No algorithm is best for every dataset.

## Logistic Regression
**Definition:** Predicts class probability.

**Purpose / when to use:** Linear baseline.

**Working:** Weighted sum through a sigmoid.

**Intuition:** p = 1/(1+e^-z)

**Key parameters:** C, class_weight

**Advantages:** Fast, probabilities

**Disadvantages:** Linear boundary

**Interview:** Why not linear regression? Outputs must be probabilities.

## K-Nearest Neighbors
**Definition:** Votes among neighbours.

**Purpose / when to use:** Small data.

**Working:** Find k closest points.

**Intuition:** majority of k

**Key parameters:** n_neighbors

**Advantages:** Simple

**Disadvantages:** Slow; needs scaling

**Interview:** How pick k? Cross-validation.

## Decision Tree Classifier
**Definition:** If-else splits.

**Purpose / when to use:** Explainable rules.

**Working:** Choose splits that make nodes purer.

**Intuition:** Gini = 1 − Σp²

**Key parameters:** max_depth, criterion

**Advantages:** No scaling

**Disadvantages:** Overfits

**Interview:** What is Gini 0? A pure node.

## Random Forest Classifier
**Definition:** Many trees voting.

**Purpose / when to use:** Tabular data.

**Working:** Bootstrap rows, random features.

**Intuition:** average of tree probabilities

**Key parameters:** n_estimators, max_depth

**Advantages:** Robust

**Disadvantages:** Less explainable

**Interview:** Why random features? To decorrelate trees.

## Support Vector Machine
**Definition:** Finds a wide-margin boundary.

**Purpose / when to use:** Small, high-dimensional data.

**Working:** Kernels allow curved boundaries.

**Intuition:** maximise margin 2/||w||

**Key parameters:** C, kernel, gamma

**Advantages:** Powerful

**Disadvantages:** Needs scaling; slow when large

**Interview:** What are support vectors? Points that define the margin.

## Naive Bayes
**Definition:** Uses Bayes' rule assuming independence.

**Purpose / when to use:** Text and fast baselines.

**Working:** Multiply class prior and feature likelihoods.

**Intuition:** P(c|x) ∝ P(c) Π P(xi|c)

**Key parameters:** var_smoothing

**Advantages:** Very fast

**Disadvantages:** Independence rarely holds

**Interview:** Why naive? Assumes features independent given class.

## Gradient Boosting
**Definition:** Trees added to fix errors.

**Purpose / when to use:** Strong tabular model.

**Working:** Each tree fits the loss gradient.

**Intuition:** F = F_prev + rate × tree

**Key parameters:** n_estimators, learning_rate, max_depth

**Advantages:** Accurate

**Disadvantages:** Needs tuning

**Interview:** Role of learning rate? Shrinks each tree's effect.

## AdaBoost
**Definition:** Reweights hard examples.

**Purpose / when to use:** Boosting simple learners.

**Working:** Raise weight of mistakes each round.

**Intuition:** final = weighted vote

**Key parameters:** n_estimators, learning_rate

**Advantages:** Simple

**Disadvantages:** Sensitive to noisy labels

**Interview:** What is a stump? A one-split tree.

## XGBoost basics
**Definition:** Regularised gradient boosting library.

**Purpose / when to use:** Large tabular problems.

**Working:** Boosted trees with penalties.

**Intuition:** objective = loss + complexity

**Key parameters:** n_estimators, learning_rate, max_depth

**Advantages:** Fast, handles missing values

**Disadvantages:** Extra dependency; tuning

**Interview:** Versus basic boosting? Adds regularisation and speed optimisations.

## Common mistakes
- Relying only on accuracy.
- Not stratifying an imbalanced split.
- Skipping scaling for distance-based models.

## Interview questions
1. **Binary vs multiclass?** Two classes vs more than two.

## Practice exercises
1. Change the threshold from 0.5 to 0.3.
2. Compare precision and recall across models.
3. Tune KNN's k.
