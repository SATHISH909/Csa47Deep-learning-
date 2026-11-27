
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, FastICA

# Load dataset
iris = load_iris()
X = StandardScaler().fit_transform(iris.data)

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# Apply ICA
ica = FastICA(n_components=2, random_state=42)
X_ica = ica.fit_transform(X)

# Compare results
print("Original Shape:", X.shape)
print("PCA Shape:", X_pca.shape)
print("ICA Shape:", X_ica.shape)

print("PCA Explained Variance:",
      pca.explained_variance_ratio_)

print("PCA Total Variance:",
      sum(pca.explained_variance_ratio_))

print("ICA Components:")
print(ica.components_)
