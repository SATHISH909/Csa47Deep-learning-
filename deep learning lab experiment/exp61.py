
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense

data = np.array([10, 12, 14, 16, 18, 20, 22, 24,
                 26, 28, 30, 32, 34, 36, 38, 40],
                dtype=float)

X = np.array([data[i:i+3] for i in range(13)])
y = np.array([data[i+3] for i in range(13)])
X = X.reshape(-1, 3, 1)

for units in [16, 32]:
    for lr in [0.001, 0.01]:
        for batch in [4, 8]:
            model = Sequential([
                LSTM(units, input_shape=(3, 1)),
                Dense(1)
            ])

            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                loss='mse'
            )

            model.fit(X, y, epochs=30,
                      batch_size=batch, verbose=0)

            loss = model.evaluate(X, y, verbose=0)

            print("Units:", units,
                  "Learning Rate:", lr,
                  "Batch Size:", batch,
                  "MSE:", round(loss, 4))
