# Interview Questions


## ML fundamentals

1. **What is machine learning?** Systems learning patterns from data to predict or decide.
2. **What is a label?** The known answer for a training row.
3. **What is generalisation?** Performing well on unseen data.
4. **What is a loss function?** A number measuring error that training minimises.
5. **What is gradient descent?** Repeatedly stepping parameters against the loss gradient.
6. **What is a learning rate?** The step size; too high diverges, too low is slow.
7. **What is an epoch?** One pass over the training data.
8. **Parametric vs non-parametric?** Fixed number of parameters vs complexity that can grow with data.
9. **What is a validation set?** Data used to choose models, separate from the test set.
10. **What is the curse of dimensionality?** With many features data becomes sparse and distances less informative.
11. **What is inductive bias?** The assumptions a model makes in order to generalise.
12. **What is data drift?** Input data changing after deployment.

## Types of ML

13. **Name the main learning types.** Supervised, unsupervised, semi-supervised, reinforcement.
14. **What is self-supervised learning?** Labels are created from the data itself.
15. **Online vs batch learning?** Updating as data arrives vs training on a fixed set.
16. **Instance-based vs model-based?** Compare with stored examples vs learn a function.
17. **What is a policy in RL?** The rule mapping states to actions.
18. **What is anomaly detection?** Finding unusual observations.
19. **Multiclass vs multilabel?** One class per row vs several labels allowed.
20. **What is ranking?** Ordering items by relevance.
21. **What is transfer learning?** Reusing knowledge from a model trained on another task.
22. **What is active learning?** The model asks for labels on the most useful rows.

## Regression

23. **What are linear regression assumptions?** Linearity, independent errors, constant variance; normal errors matter for inference.
24. **What is multicollinearity?** Strongly correlated features that make coefficients unstable.
25. **What is VIF?** A measure of how much correlation inflates a coefficient's variance.
26. **What is least squares?** Choosing coefficients that minimise squared residuals.
27. **Why squared error?** It penalises large errors and is easy to optimise.
28. **Can R² be negative?** Yes, when the model is worse than predicting the mean.
29. **What is elastic net?** A mix of L1 and L2 penalties.
30. **What is heteroscedasticity?** Error variance that changes across predictions.
31. **How to handle outliers in regression?** Investigate, transform, or use a robust loss such as Huber.
32. **Why can trees not extrapolate?** Predictions are averages of training targets.
33. **What is a residual plot for?** Spotting patterns the model missed.

## Classification

34. **Why is it called logistic regression?** It regresses the log-odds, then classifies.
35. **What are odds?** p divided by (1 − p).
36. **Which loss does logistic regression use?** Log loss.
37. **What is a decision boundary?** The surface separating predicted classes.
38. **Gini vs entropy?** Both measure impurity; results are usually similar.
39. **What is information gain?** Reduction in impurity after a split.
40. **What is pruning?** Removing branches to reduce overfitting.
41. **What is the kernel trick?** Computing similarity in a richer space without building it.
42. **What does C do in SVM?** Large C penalises mistakes more, so less regularisation.
43. **What does gamma do in RBF?** Higher gamma makes each point's influence more local.
44. **What is Laplace smoothing?** Adding counts to avoid zero probabilities.
45. **Softmax vs sigmoid?** Distribution over classes vs one independent probability.
46. **What is one-vs-rest?** One binary classifier per class.

## Unsupervised learning

47. **How does K-Means work?** Assign points to nearest centre, update centres, repeat.
48. **What is k-means++?** Smarter spread-out initial centres.
49. **What is the elbow method?** Looking for where extra clusters stop reducing inertia much.
50. **What is silhouette score?** How close a point is to its own cluster versus others.
51. **What is a dendrogram?** A tree showing the order of cluster merges.
52. **Name linkage types.** Single, complete, average, Ward.
53. **When use DBSCAN?** Irregular shapes and noise.
54. **DBSCAN weakness?** Clusters with very different densities.
55. **What is a principal component?** A direction of maximum remaining variance.
56. **Why scale before PCA?** Large-scale features would dominate.
57. **What is support?** Fraction of transactions containing an itemset.
58. **What does lift below 1 mean?** A negative association.
59. **What is Apriori?** Frequent itemset search that prunes using infrequent subsets.

## Data preprocessing

60. **How handle missing categories?** Most frequent value or a separate Missing category.
61. **What does MCAR mean?** Missingness unrelated to any data.
62. **What is a missing indicator?** A column flagging that a value was imputed.
63. **When use one-hot?** Unordered categories with manageable cardinality.
64. **How handle high cardinality?** Group rare values, hashing or cross-fitted target encoding.
65. **Do trees need scaling?** Usually not.
66. **Why is leakage dangerous?** Offline scores look good but real performance is poor.
67. **What is stratification?** Keeping class proportions in splits.
68. **How split time series?** By time, training on the past only.
69. **What is group splitting?** Keeping rows from one person in one split.

## Feature engineering

70. **What is binning?** Turning numbers into intervals.
71. **What are interaction features?** Combinations such as products of columns.
72. **How encode cyclic time?** Use sine and cosine.
73. **What is TF-IDF?** Word weight favouring terms frequent in a document but rare overall.
74. **Filter, wrapper, embedded?** Score features, search subsets with a model, select during training.
75. **What is permutation importance?** Score drop after shuffling a feature.
76. **Problem with impurity importance?** It favours features with many split points.
77. **When is log transform invalid?** For values at or below −1 with log1p.
78. **What is target leakage?** A feature containing information unavailable at prediction time.
79. **What is a power transform?** Box-Cox or Yeo-Johnson to reduce skew.

## Model evaluation

80. **What is a confusion matrix?** Counts of actual versus predicted classes.
81. **What is specificity?** TN / (TN + FP).
82. **ROC vs precision-recall curve?** Precision-recall is more informative for rare positives.
83. **What does AUC 0.5 mean?** Ranking no better than chance.
84. **What is calibration?** Predicted probabilities matching observed frequencies.
85. **Macro vs weighted F1?** Equal class weight vs weight by class size.
86. **MAE vs RMSE?** RMSE is more sensitive to large errors.
87. **Why adjusted R²?** It penalises extra features.
88. **What is leave-one-out CV?** Each row is validated once.
89. **Is 99% accuracy always good?** No, not if 99% of rows are one class.
90. **How choose a threshold?** From error costs, on validation data.

## Overfitting and underfitting

91. **How detect overfitting?** A large gap between train and validation scores.
92. **How reduce overfitting?** More data, regularisation, simpler model, early stopping.
93. **How fix underfitting?** Better features, more complex model, less regularisation.
94. **What is regularisation?** Penalising complexity.
95. **L1 vs L2?** L1 can zero weights; L2 shrinks them.
96. **What is early stopping?** Stopping when validation loss stops improving.
97. **What is a learning curve?** Score against training size.
98. **Does more data fix high bias?** Usually not.
99. **What is the bias-variance tradeoff?** Simpler models miss patterns; complex ones are unstable.
100. **Can you overfit the validation set?** Yes, by trying very many options.

## Ensemble learning

101. **Why do ensembles work?** Errors that differ partly cancel out.
102. **What is bootstrap sampling?** Sampling rows with replacement.
103. **What is out-of-bag error?** Testing each tree on rows it did not sample.
104. **Do more forest trees overfit?** Adding trees mainly stabilises; it costs time.
105. **What is stacking?** A model that learns from other models' out-of-fold predictions.
106. **AdaBoost vs gradient boosting?** Reweights examples vs fits loss gradients.
107. **What is shrinkage?** Scaling each new tree by the learning rate.
108. **What is subsampling in boosting?** Using part of the data per tree.
109. **What does XGBoost add?** Regularisation, second-order gradients, missing value handling.

## Hyperparameter tuning

110. **Give hyperparameter examples.** k, max_depth, C, learning_rate.
111. **Why random search?** Explores more distinct values per important setting.
112. **What is Bayesian optimisation?** Using past trials to pick the next candidate.
113. **What is refit in GridSearchCV?** Training the best setting on all training data.
114. **How name pipeline parameters?** step__parameter.
115. **Why a log scale for C?** Useful values span orders of magnitude.
116. **What does n_jobs=-1 do?** Uses all processors.
117. **Which score guides tuning?** The metric that matches the goal.

## Scikit-learn

118. **fit vs predict?** Learn from data vs produce outputs.
119. **What is transform?** Apply learned preprocessing.
120. **What does predict_proba return?** One probability per class.
121. **Pipeline vs ColumnTransformer?** Sequential steps vs different steps per column set.
122. **Why random_state?** Reproducible randomness.
123. **OrdinalEncoder vs LabelEncoder?** Feature columns vs target.
124. **How load a CSV?** pandas read_csv.
125. **What is clone?** A fresh unfitted copy of an estimator.
126. **What is make_pipeline?** A pipeline with automatic step names.

## Scenario-based questions

127. **Train 99%, test 70%. What now?** Check leakage and splits, then reduce complexity or add data.
128. **Only 1% fraud. Which metric?** Precision, recall and PR AUC, chosen by cost.
129. **Model degrades after launch. Why?** Drift, pipeline mismatch or changed behaviour; monitor and retrain.
130. **Stakeholders want explanations. Which model?** Start with linear or a shallow tree.
131. **A feature gives near-perfect scores. Concern?** Probable target leakage.
132. **30% of a column is missing. What do you do?** Find out why, then compare dropping, imputing and an indicator.
133. **Predictions must be fast. What matters?** Model size, latency and simple features.
134. **Little labelled data?** Simple models, cross-validation, semi-supervised or transfer learning.
135. **New category appears in production?** Encoder ignores unknowns; log and retrain.
136. **How would you prove a model is useful?** Compare with a baseline and measure the business outcome.

## Practical coding questions

137. **Split with stratification?** `train_test_split(X, y, stratify=y, random_state=42)`
138. **Impute then scale?** `make_pipeline(SimpleImputer(), StandardScaler())`
139. **Five-fold cross-validation?** `cross_val_score(model, X, y, cv=5)`
140. **Get tree importances?** `model.feature_importances_` after fit
141. **Save a model?** `joblib.dump(model, "model.joblib")`
142. **Count missing per column?** `df.isna().sum()`
143. **Compute precision from counts?** `tp / (tp + fp) if tp + fp else 0.0`
144. **Write sigmoid?** `1 / (1 + np.exp(-z))`
145. **Find duplicate rows?** `df[df.duplicated()]`
146. **Select numeric columns?** `df.select_dtypes(include="number")`
147. **Group and average?** `df.groupby("city")["score"].mean()`
148. **One-hot with pandas?** `pd.get_dummies(df, columns=["city"])`
149. **Compute MSE with NumPy?** `np.mean((y - y_pred) ** 2)`
150. **Get positive-class probabilities?** `model.predict_proba(X)[:, 1]`
