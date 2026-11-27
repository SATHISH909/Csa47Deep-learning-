
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load dataset
iris = load_iris()
X = StandardScaler().fit_transform(iris.data)

# Apply PCA
pca = PCA()
pca.fit(X)

# Calculate cumulative variance
variance = np.cumsum(pca.explained_variance_ratio_)

# Find components for 95% variance
components = np.argmax(variance >= 0.95) + 1

print("Explained Variance:", pca.explained_variance_ratio_)
print("Cumulative Variance:", variance)
print("Components required for 95%:", components)

# Plot variance
plt.plot(range(1, len(variance) + 1), variance, marker='o')
plt.axhline(y=0.95, linestyle='--')
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA Explained Variance")
plt.show()
