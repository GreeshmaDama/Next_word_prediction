# N-gram Next Word Prediction

This project implements a next-word prediction system using **n-gram language models** (1-gram, 2-gram, and 3-gram) with Laplace smoothing. Users can type a sequence of words and get word suggestions based on the trained model.

---

## Features
- Preprocesses text data (tokenization, lowercasing, unknown words `<unk>` handling)
- Train/test split from corpus
- N-gram counts (unigram, bigram, trigram)
- Probability estimation with Laplace smoothing
- Next-word suggestion based on previous words
- Calculates **perplexity** of sentences

---

## Usage
1. Clone the repository:
```bash
git clone https://github.com/yourusername/ngram_next_word_prediction.git
cd ngram_next_word_prediction
