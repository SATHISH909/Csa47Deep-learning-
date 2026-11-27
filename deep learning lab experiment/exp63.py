
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

texts = [
    "payment failed", "money deducted", "refund not received",
    "wrong payment", "transaction failed", "payment issue",
    "delivery delayed", "order not delivered", "late delivery",
    "package missing", "delivery problem", "shipping delayed",
    "product damaged", "wrong product", "defective item",
    "product broken", "quality issue", "damaged goods"
]

labels = np.array([0]*6 + [1]*6 + [2]*6)

tokenizer = Tokenizer()
tokenizer.fit_on_texts(texts)

X = pad_sequences(tokenizer.texts_to_sequences(texts),
                  maxlen=5)

X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.3, random_state=42,
    stratify=labels
)

model = Sequential([
    Embedding(100, 16),
    SimpleRNN(16),
    Dense(3, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(X_train, y_train, epochs=30, verbose=0)

pred = model.predict(X_test).argmax(axis=1)

print(classification_report(
    y_test, pred,
    labels=[0, 1, 2],
    target_names=['Payment', 'Delivery', 'Product']
))
