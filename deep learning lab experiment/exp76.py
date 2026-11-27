
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import FactorAnalysis

# Customer data: Spending, Visits, Purchases, Discounts
data = np.array([
    [500, 10, 8, 20],
    [600, 12, 9, 25],
    [300, 5, 4, 10],
    [800, 15, 12, 30],
    [400, 7, 6, 15],
    [900, 18, 14, 35],
    [350, 6, 5, 12],
    [750, 14, 11, 28]
])

# Standardize data
X = StandardScaler().fit_transform(data)

# Apply Factor Analysis
fa = FactorAnalysis(n_components=2, random_state=42)
factors = fa.fit_transform(X)

print("Original Data Shape:", X.shape)
print("Reduced Data Shape:", factors.shape)
print("Factor Loadings:")
print(fa.components_)
print("Customer Factor Scores:")
print(factors)
