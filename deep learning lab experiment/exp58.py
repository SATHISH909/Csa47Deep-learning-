
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

data = np.array([
    [30, 100, 5], [32, 102, 6],
    [34, 104, 7], [36, 106, 8],
    [38, 108, 9], [40, 110, 10],
    [42, 112, 11], [44, 114, 12]
], dtype=float)

X = np.array([data[i:i+3] for i in range(5)])
y = data[3:]

model = Sequential([
    SimpleRNN(32, return_sequences=True,
              input_shape=(3, 3)),
    SimpleRNN(16),
    Dense(3)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=100, verbose=0)

prediction = model.predict(X[:1])

print("Predicted Machine Readings:")
print(prediction[0])
