
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import FactorAnalysis

# Student records: Maths, Science, English, Computer
data = np.array([
    [80, 85, 70, 90],
    [75, 80, 65, 85],
    [90, 95, 80, 95],
    [60, 65, 75, 70],
    [85, 90, 78, 92],
    [70, 72, 68, 80],
    [95, 92, 85, 98],
    [65, 70, 72, 75]
])

# Standardize data
X = StandardScaler().fit_transform(data)

# Apply Factor Analysis
fa = FactorAnalysis(n_components=2, random_state=42)
factors = fa.fit_transform(X)

print("Original Data Shape:", X.shape)
print("Extracted Factors Shape:", factors.shape)
print("Factor Loadings:")
print(fa.components_)
print("Student Factor Scores:")
print(factors)
