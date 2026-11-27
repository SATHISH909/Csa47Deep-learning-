
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Generate sample healthcare data
X, y = make_classification(
    n_samples=1000,
    n_features=8,
    n_classes=2,
    random_state=42
)

# Preprocess data
X = StandardScaler().fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Build deep learning model
model = Sequential([
    Dense(16, activation='relu', input_shape=(8,)),
    Dense(8, activation='relu'),
    Dense(1, activation='sigmoid')
])

# Compile and train
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(X_train, y_train, epochs=20, batch_size=16, verbose=0)

# Evaluate model
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

predictions = (model.predict(X_test, verbose=0) > 0.5).astype(int)

print("Healthcare Application Results")
print("Accuracy:", accuracy)
print("Loss:", loss)
print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Predict risk for a new sample
sample = X_test[:1]
prediction = model.predict(sample, verbose=0)[0][0]

print("Predicted Risk Probability:", prediction)
print("Prediction:", "High Risk" if prediction > 0.5 else "Low Risk")
