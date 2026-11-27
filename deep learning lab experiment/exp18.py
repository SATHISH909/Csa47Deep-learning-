
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Sample house price dataset
X = np.arange(1, 21).reshape(-1, 1)
y = 5 * X.ravel()**2 + 10 * X.ravel() + np.random.randn(20) * 20

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Test different polynomial degrees
for degree in [1, 2, 5, 10]:
    poly = PolynomialFeatures(degree=degree)

    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_poly, y_train)

    train_pred = model.predict(X_train_poly)
    test_pred = model.predict(X_test_poly)

    train_error = mean_squared_error(y_train, train_pred)
    test_error = mean_squared_error(y_test, test_pred)

    print("\nPolynomial Degree:", degree)
    print("Training Error:", train_error)
    print("Testing Error:", test_error)

# Plot actual data
plt.scatter(X, y, color='blue', label='Actual Data')
plt.xlabel("House Area")
plt.ylabel("House Price")
plt.title("Polynomial Regression")
plt.legend()
plt.show()
