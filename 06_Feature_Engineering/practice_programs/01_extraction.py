"""
Feature extraction with PCA

Definition:
Making new combined features.

Purpose:
Compress 30 columns.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

X = StandardScaler().fit_transform(load_breast_cancer().data)
pca = PCA(n_components=0.95).fit(X)  # keep 95% of variance
print("Components needed:", pca.n_components_)

# Expected Output:
# Components needed: 10
