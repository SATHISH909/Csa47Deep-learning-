
import numpy as np
import matplotlib.pyplot as plt

# Define Gaussian parameters
mean = [5, 10]
covariance = [[2, 0.5], [0.5, 3]]

# Generate synthetic data
np.random.seed(42)
data = np.random.multivariate_normal(
    mean, covariance, 1000
)

# Estimate parameters
estimated_mean = np.mean(data, axis=0)
estimated_covariance = np.cov(data.T)

print("Actual Mean:", mean)
print("Estimated Mean:", estimated_mean)
print("Actual Covariance:")
print(covariance)
print("Estimated Covariance:")
print(estimated_covariance)

# Visualize distribution
plt.scatter(data[:, 0], data[:, 1], alpha=0.5)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Multivariate Gaussian Distribution")
plt.show()
