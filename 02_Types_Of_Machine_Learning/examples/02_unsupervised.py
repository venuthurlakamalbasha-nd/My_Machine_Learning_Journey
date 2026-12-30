"""
Example: Unsupervised Learning (K-Means)

Definition: Finding structure without labels.
Purpose: Group iris flowers by measurements.
"""
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

X = load_iris().data                        # labels are deliberately ignored
X_scaled = StandardScaler().fit_transform(X)  # K-Means is distance based

model = KMeans(n_clusters=3, n_init=10, random_state=42)
labels = model.fit_predict(X_scaled)

print("Cluster sizes:", sorted([int((labels == i).sum()) for i in range(3)]))
print(f"Inertia: {model.inertia_:.2f}")     # lower means tighter clusters

# Expected Output:
# Cluster sizes: [47, 50, 53]
# Inertia: 139.82
