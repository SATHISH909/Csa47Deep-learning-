
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Load handwritten digit dataset
digits = load_digits()
X, y = digits.data, digits.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train neural network
model = MLPClassifier(hidden_layer_sizes=(50, 30),
                      max_iter=500,
                      random_state=42)

model.fit(X_train, y_train)

# Predict and evaluate
pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))
print("Predicted Digits:", pred[:10])
