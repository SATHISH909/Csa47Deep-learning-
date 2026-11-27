
import numpy as np
from tensorflow.keras import Model
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

english = ["hello", "how are you", "good morning",
           "thank you", "good night"]

french = ["bonjour", "comment allez vous", "bonjour",
          "merci", "bonne nuit"]

enc = Tokenizer()
dec = Tokenizer(filters='')
enc.fit_on_texts(english)
dec.fit_on_texts(["<start> " + s + " <end>" for s in french])

X = pad_sequences(enc.texts_to_sequences(english), padding='post')

seq = dec.texts_to_sequences(
    ["<start> " + s + " <end>" for s in french]
)
Y = pad_sequences(seq, padding='post')

decoder_in = Y[:, :-1]
decoder_out = Y[:, 1:]

vocab_in = len(enc.word_index) + 1
vocab_out = len(dec.word_index) + 1

encoder_input = Input(shape=(None,))
e = Embedding(vocab_in, 32)(encoder_input)
_, h, c = LSTM(64, return_state=True)(e)

decoder_input = Input(shape=(None,))
d = Embedding(vocab_out, 32)(decoder_input)
d, _, _ = LSTM(64, return_sequences=True,
               return_state=True)(d, initial_state=[h, c])
output = Dense(vocab_out, activation='softmax')(d)

model = Model([encoder_input, decoder_input], output)

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit([X, decoder_in],
          np.expand_dims(decoder_out, -1),
          epochs=300, verbose=0)

print("LSTM Translation Model Trained Successfully")
print("English:", english[0])
print("French:", french[0])
