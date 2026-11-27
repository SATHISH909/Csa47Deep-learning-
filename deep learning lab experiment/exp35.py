
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Generate dataset
X, y = make_classification(n_samples=200, n_features=10,
                           random_state=42)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model without regularization
m1 = MLPClassifier(hidden_layer_sizes=(50,),
                   max_iter=1000, random_state=42)

# Model with L2 regularization
m2 = MLPClassifier(hidden_layer_sizes=(50,),
                   alpha=0.1, max_iter=1000,
                   random_state=42)

m1.fit(X_train, y_train)
m2.fit(X_train, y_train)

print("Without Regularization:",
      accuracy_score(y_test, m1.predict(X_test)))

print("With Regularization:",
      accuracy_score(y_test, m2.predict(X_test)))
