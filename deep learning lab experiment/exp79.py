
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

# Generate customer data
np.random.seed(42)
data1 = np.random.normal([25, 30], 5, (100, 2))
data2 = np.random.normal([60, 70], 5, (100, 2))
data3 = np.random.normal([85, 25], 5, (100, 2))

X = np.vstack((data1, data2, data3))

# Apply Gaussian Mixture Model
gmm = GaussianMixture(n_components=3, random_state=42)
gmm.fit(X)

# Predict clusters and probabilities
clusters = gmm.predict(X)
probabilities = gmm.predict_proba(X)

print("Cluster Labels:")
print(clusters[:10])

print("Cluster Probabilities:")
print(probabilities[:5])

# Visualize clusters
plt.scatter(X[:, 0], X[:, 1], c=clusters, cmap='viridis')
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation using GMM")
plt.show()
