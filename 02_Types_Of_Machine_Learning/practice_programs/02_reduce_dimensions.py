"""
Program: Reduce 4 features to 2 with PCA

Problem: Summarise iris measurements in two columns.
Concept: Dimensionality reduction.  Difficulty: Beginner
"""
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

X = StandardScaler().fit_transform(load_iris().data)
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X)

print("Shape:", X.shape, "->", X_2d.shape)
print(f"Variance kept: {pca.explained_variance_ratio_.sum():.3f}")

# Expected Output:
# Shape: (150, 4) -> (150, 2)
# Variance kept: 0.958
