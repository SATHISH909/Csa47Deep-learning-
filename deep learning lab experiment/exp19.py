
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.metrics import mean_squared_error

# Sample financial dataset
np.random.seed(42)
X = np.random.rand(100, 4) * 100
y = 5*X[:, 0] + 3*X[:, 1] + 2*X[:, 2] + np.random.randn(100)*10

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create models
models = {
    "Linear Regression": LinearRegression(),
    "L1 (Lasso)": Lasso(alpha=1.0),
    "L2 (Ridge)": Ridge(alpha=1.0)
}

# Train and evaluate models
for name, model in models.items():
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    error = mean_squared_error(y_test, predictions)

    print("\n", name)
    print("Coefficients:", model.coef_)
    print("Mean Squared Error:", error)
