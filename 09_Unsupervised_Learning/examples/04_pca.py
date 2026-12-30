"""
Principal Component Analysis

Definition:
Projects data onto high-variance directions.

Purpose:
Reduce wine features.
"""
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

pca = PCA(n_components=3).fit(StandardScaler().fit_transform(load_wine().data))
print("Variance ratio:", pca.explained_variance_ratio_.round(3).tolist())

# Expected Output:
# Variance ratio: [0.362, 0.192, 0.111]
