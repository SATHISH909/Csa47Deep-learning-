
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

# Generate dataset
X, y = make_regression(
    n_samples=200,
    n_features=5,
    noise=10,
    random_state=42
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Different learning rates
learning_rates = [0.001, 0.01, 0.1]

for lr in learning_rates:
    model = MLPRegressor(
        hidden_layer_sizes=(50,),
        learning_rate_init=lr,
        max_iter=500,
        random_state=42
    )

    model.fit(X_train, y_train)

    print("\nLearning Rate:", lr)
    print("Iterations:", model.n_iter_)
    print("Final Loss:", model.loss_)
    print("Test Score:", model.score(X_test, y_test))

    plt.plot(model.loss_curve_, label=f"LR={lr}")

# Display convergence graph
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("Learning Rate Comparison")
plt.legend()
plt.show()
