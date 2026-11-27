
import tensorflow as tf
from tensorflow.keras import layers, models

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_train = x_train[..., None] / 255.0
x_test = x_test[..., None] / 255.0

for use_bn in [False, True]:
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3),
        *([layers.BatchNormalization()] if use_bn else []),
        layers.Activation('relu'),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(10, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    print("\nBatch Normalization:", use_bn)
    model.fit(x_train, y_train, epochs=3, verbose=1)
    model.evaluate(x_test, y_test, verbose=1)
