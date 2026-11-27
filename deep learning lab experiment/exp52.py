
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

# Sample electricity consumption data
data = np.array([100, 110, 120, 115, 130, 140,
                 135, 150, 160, 155, 170, 180])

X, y = [], []

for i in range(len(data)-3):
    X.append(data[i:i+3])
    y.append(data[i+3])

X = np.array(X).reshape(-1, 3, 1)
y = np.array(y)

model = Sequential([
    SimpleRNN(16, activation='tanh',
              input_shape=(3, 1)),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=100, verbose=0)

test = np.array([160, 155, 170]).reshape(1, 3, 1)
prediction = model.predict(test)

print("Predicted Electricity Consumption:",
      prediction[0][0])
