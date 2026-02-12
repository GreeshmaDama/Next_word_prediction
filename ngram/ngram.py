import math
import random
import numpy as np
import pandas as pd
import nltk
nltk.data.path.append('.')
from nltk.tokenize import word_tokenize

# --- Load Data ---
with open("en_US.txt", "r", encoding="utf8") as f:
    data = f.read()
print("Data type:", type(data))

# --- Split and tokenize ---
def split_to_sentences(data):
    sentences = data.split('\n')
    sentences = [s.strip() for s in sentences if len(s.strip()) > 0]
    return sentences

def tokenize_sentences(sentences):
    tokenized_sentences = []
    for sentence in sentences:
        tokenized_sentences.append(word_tokenize(sentence.lower()))
    return tokenized_sentences

def get_tokenized_data(data):
    sentences = split_to_sentences(data)
    return tokenize_sentences(sentences)

tokenized_data = get_tokenized_data(data)

# --- Train-test split ---
train_size = int(len(tokenized_data) * 0.8)
train_data = tokenized_data[:train_size]
test_data = tokenized_data[train_size:]

print(f"{len(tokenized_data)} data are split into {len(train_data)} train and {len(test_data)} test set")

# --- Vocabulary ---
def count_words(tokenized_sentences):
    word_counts = {}
    for sentence in tokenized_sentences:
        for token in sentence:
            word_counts[token] = word_counts.get(token, 0) + 1
    return word_counts

def get_words_with_nplus_frequency(tokenized_sentences, count_threshold):
    word_counts = count_words(tokenized_sentences)
    return [w for w, c in word_counts.items() if c >= count_threshold]

def replace_oov_words_by_unk(tokenized_sentences, vocabulary, unknown_token="<unk>"):
    vocabulary = set(vocabulary)
    replaced = []
    for sentence in tokenized_sentences:
        replaced.append([token if token in vocabulary else unknown_token for token in sentence])
    return replaced

def preprocess_data(train_data, test_data, count_threshold=2):
    vocab = get_words_with_nplus_frequency(train_data, count_threshold)
    train_repl = replace_oov_words_by_unk(train_data, vocab)
    test_repl = replace_oov_words_by_unk(test_data, vocab)
    return train_repl, test_repl, vocab

train_data_processed, test_data_processed, vocabulary = preprocess_data(train_data, test_data, count_threshold=2)

print(f"Size of vocabulary: {len(vocabulary)}")

# --- N-gram counts ---
def count_n_grams(data, n, start_token='<s>', end_token='<e>'):
    n_grams = {}
    for sentence in data:
        sentence = [start_token]*n + sentence + [end_token]
        for i in range(len(sentence)-n+1):
            n_gram = tuple(sentence[i:i+n])
            n_grams[n_gram] = n_grams.get(n_gram, 0) + 1
    return n_grams

# Compute 1-,2-,3-gram counts
n_gram_counts_list = []
for n in range(1, 4):
    print(f"Computing {n}-gram counts...")
    n_gram_counts = count_n_grams(train_data_processed, n)
    n_gram_counts_list.append(n_gram_counts)

print("All n-gram counts computed!")

# --- Probability estimation ---
def estimate_probability(word, previous_n_gram, n_gram_counts, n_plus1_gram_counts, vocab_size, k=1.0):
    previous_n_gram = tuple(previous_n_gram)
    prev_count = n_gram_counts.get(previous_n_gram, 0)
    n_plus1_count = n_plus1_gram_counts.get(previous_n_gram + (word,), 0)
    return (n_plus1_count + k) / (prev_count + k * vocab_size)

def estimate_probabilities(previous_n_gram, n_gram_counts, n_plus1_gram_counts, vocabulary, k=1.0):
    vocabulary = vocabulary + ["<e>", "<unk>"]
    vocab_size = len(vocabulary)
    probs = {}
    for word in vocabulary:
        probs[word] = estimate_probability(word, previous_n_gram, n_gram_counts, n_plus1_gram_counts, vocab_size, k)
    return probs

def suggest_a_word(previous_tokens, n_gram_counts, n_plus1_gram_counts, vocabulary, k=1.0, start_with=None):
    n = len(list(n_gram_counts.keys())[0])
    prev_n_gram = previous_tokens[-n:] if len(previous_tokens) >= n else ["<s>"]*(n-len(previous_tokens)) + previous_tokens
    probs = estimate_probabilities(prev_n_gram, n_gram_counts, n_plus1_gram_counts, vocabulary, k)
    suggestion, max_prob = None, 0
    for w, p in probs.items():
        if start_with and not w.startswith(start_with):
            continue
        if p > max_prob:
            suggestion, max_prob = w, p
    return suggestion, max_prob

def get_suggestions(previous_tokens, n_gram_counts_list, vocabulary, k=1.0, start_with=None):
    suggestions = []
    for i in range(len(n_gram_counts_list)-1):
        suggestions.append(suggest_a_word(previous_tokens, n_gram_counts_list[i], n_gram_counts_list[i+1], vocabulary, k, start_with))
    return suggestions

# --- Interactive next-word suggestions ---
print("\nType a sequence of words and get next-word suggestions (type 'exit' to quit):")
while True:
    user_input = input("\nYour words: ").strip()
    if user_input.lower() == "exit":
        break
    previous_tokens = user_input.lower().split()
    suggestions = get_suggestions(previous_tokens, n_gram_counts_list, vocabulary, k=1.0)
    print(f"Previous words: {previous_tokens}")
    print(f"Suggestions (1-gram -> 3-gram): {suggestions}")
