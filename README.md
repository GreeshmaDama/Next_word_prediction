# Next Word Prediction / Auto Text Completion System

This project implements a **Next Word Prediction / Auto Text Completion system** using two approaches: **N-gram** models and **LSTM** (Long Short-Term Memory) neural networks.  
The system predicts the most likely next word given a sequence of words.

---

## Project Overview

Next word prediction is a key feature in many applications like text messaging, search engines, and writing assistants.  
This project demonstrates two approaches:

1. **N-gram Model**: Uses statistical probabilities from a corpus to predict the next word.
2. **LSTM Model**: Uses a neural network to learn word sequences and predict the next word.

---

## Folder Structure


---

## Features

### N-gram Model
- Supports **1-gram, 2-gram, 3-gram models**.
- Handles out-of-vocabulary words using `<unk>` token.
- Computes **perplexity** of sentences.
- Provides **interactive next-word suggestions** based on user input.
- Fast and lightweight.

**Usage:**
```bash
cd ngram
python ngram.py

**Example:**
Your words: I like
Suggestions (1-gram -> 3-gram): [('a', 0.014), ('the', 0.001)]
```

### LSTM Model
-Uses a deep learning approach to predict the next word
-Learns long-term dependencies in text
-Tokenizes text and converts words to numerical sequences
-Support text generation and auto-completion

**Usage:**
```bash
cd lstm
python lstm_model.py

**Example**
Input: "I like"
Predicted Next Word: "to"
```
**Install dependencies using:**
```bash
pip install numpy pandas nltk tensorflow keras
```

Running the project:
1.Clone the repository
```bash
git clone https://github.com/yourusername/next_word_prediction.git
cd next_word_prediction
```
2.Run N-gram Model:
```bash
cd ngram
python ngram.py
```
3. Run LSTM model:
```bash
cd lstm
python lstm_model.py
```