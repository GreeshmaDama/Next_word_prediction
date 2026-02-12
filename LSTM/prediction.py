# predict.py
# -*- coding: utf-8 -*-
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
import nltk
from nltk.tokenize import word_tokenize
import re

nltk.download('punkt')

# -----------------------------
# 1. Load text data to recreate tokenizer
# -----------------------------
with open("en_US.txt", "r", encoding="utf8") as file:
    lines = file.readlines()

# Optional: use same subset as training
lines = lines[:1000]

data = ' '.join(lines)
cleaned = re.sub(r'\W+', ' ', data).lower()
tokens = word_tokenize(cleaned)

train_len = 4  # must match lstm.py
text_sequences = []
for i in range(train_len, len(tokens)):
    seq = tokens[i-train_len:i]
    text_sequences.append(seq)

# Recreate tokenizer
tokenizer = Tokenizer()
tokenizer.fit_on_texts(text_sequences)
vocabulary_size = len(tokenizer.word_index) + 1

seq_len = train_len - 1  # input sequence length

# -----------------------------
# 2. Load the trained model
# -----------------------------
model = load_model("mymodel3.h5")

# -----------------------------
# 3. Predict loop
# -----------------------------
print("Type a few words and press Enter (type 'exit' to quit):")

while True:
    input_text = input("> ").strip().lower()
    if input_text == "exit":
        break

    # Tokenize and encode
    encoded_text = tokenizer.texts_to_sequences([input_text])[0]
    pad_encoded = pad_sequences([encoded_text], maxlen=seq_len, truncating='pre')

    # Predict probabilities for next word
    preds = model.predict(pad_encoded, verbose=0)[0]

    # Suggest top 3 next words
    top_indices = preds.argsort()[-3:][::-1]
    print("Next word suggestions:")
    for i in top_indices:
        word = tokenizer.index_word[i]
        print("-", word)
