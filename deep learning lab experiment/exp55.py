
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.metrics import mean_absolute_error, mean_squared_error

data = np.array([100, 105, 110, 108, 115, 120,
                 125, 123, 130, 135, 140, 145])

X = np.array([data[i:i+3] for i in range(9)])
y = np.array([data[i+3] for i in range(9)])
X = X.reshape(9, 3, 1)

model = Sequential([
    LSTM(32, input_shape=(3, 1)),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=100, verbose=0)

pred = model.predict(X).flatten()

print("MAE:", mean_absolute_error(y, pred))
print("MSE:", mean_squared_error(y, pred))
print("RMSE:", np.sqrt(mean_squared_error(y, pred)))
