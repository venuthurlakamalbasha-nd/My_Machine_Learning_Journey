# 09. Unsupervised Learning

Finding structure in data without labels.

**Why use it:** To group, compress or find co-occurrences.

**Applications:** Segmentation, anomaly detection, basket analysis.

## How it works
- **K-Means:** choose k → assign to nearest centre → move centres → repeat.
- **Hierarchical:** merge the closest clusters step by step (dendrogram).
- **DBSCAN:** grow clusters from dense points; sparse points are noise (-1).
- **PCA:** find directions of greatest variance.
- **Association rules:** find frequent itemsets, then rules.

## Formulas and intuition
Inertia = Σ||x − centre||². Silhouette ranges −1 to 1. PCA uses eigenvectors of the covariance matrix. Lift = confidence / support of the consequent.

**Advantages:** no labels needed. **Limitations:** results are harder to validate.
## Common mistakes
- Not scaling before distance methods.
- Treating cluster numbers as ordered.
- Reading the elbow as an exact answer.

## Interview questions
1. **K-Means limits?** Needs k; prefers round, similar-sized clusters.
2. **DBSCAN parameters?** eps and min_samples.
3. **Is PCA feature selection?** No, it creates combined features.

## Practice exercises
1. Try linkage='average'.
2. Change eps and count noise points.
3. Add an item to the baskets.
