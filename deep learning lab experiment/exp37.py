
from sklearn.datasets import make_classification
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

# Generate customer dataset
X, y = make_classification(n_samples=200, n_features=5,
                           random_state=42)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Without L2 regularization
m1 = MLPClassifier(hidden_layer_sizes=(10,),
                   alpha=0, max_iter=1000,
                   random_state=42)

# With L2 regularization
m2 = MLPClassifier(hidden_layer_sizes=(10,),
                   alpha=0.1, max_iter=1000,
                   random_state=42)

m1.fit(X_train, y_train)
m2.fit(X_train, y_train)

print("Without L2 Accuracy:",
      accuracy_score(y_test, m1.predict(X_test)))

print("With L2 Accuracy:",
      accuracy_score(y_test, m2.predict(X_test)))

print("Without L2 Weight:",
      np.linalg.norm(m1.coefs_[0]))

print("With L2 Weight:",
      np.linalg.norm(m2.coefs_[0]))
