
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.metrics import mean_squared_error

# Load dataset
iris = load_iris()
X = StandardScaler().fit_transform(iris.data)

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)
reconstructed_pca = pca.inverse_transform(X_pca)

# Apply Factor Analysis
fa = FactorAnalysis(n_components=2, random_state=42)
X_fa = fa.fit_transform(X)
reconstructed_fa = X_fa @ fa.components_ + fa.mean_

# Calculate reconstruction errors
pca_error = mean_squared_error(X, reconstructed_pca)
fa_error = mean_squared_error(X, reconstructed_fa)

print("PCA Reduced Shape:", X_pca.shape)
print("Factor Analysis Shape:", X_fa.shape)
print("PCA Reconstruction Error:", pca_error)
print("Factor Analysis Reconstruction Error:", fa_error)
