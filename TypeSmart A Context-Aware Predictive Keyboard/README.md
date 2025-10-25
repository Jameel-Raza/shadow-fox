# Autocorrect System

This project implements an autocorrect system using both N-gram and Recurrent Neural Network (RNN) language models. It provides functionality for predicting the next word in a sequence and suggesting corrections for misspelled words.

## Project Structure

- `autocorrect_system.py`: The main script that integrates the N-gram and RNN models, handles word prediction, and suggests corrections.
- `ngram_model.py`: Implements the N-gram language model for next-word prediction.
- `rnn_model.py`: Implements the Recurrent Neural Network (RNN) language model for next-word prediction.
- `data_preprocessing.py`: Contains utility functions for text preprocessing, including tokenization, lowercasing, and calculating edit distance for spell correction.

## Features

- **N-gram Language Model**: Predicts the next word based on the frequency of word sequences in a training corpus.
- **Recurrent Neural Network (RNN) Language Model**: A more advanced model capable of capturing longer-range dependencies in text for next-word prediction.
- **Spell Correction**: Suggests corrections for misspelled words using edit distance and a vocabulary derived from the training corpus.

## Setup and Installation

1. **Clone the repository (if applicable):**
   ```bash
   git clone <repository_url>
   cd autocorrect-system
   ```

2. **Install dependencies:**
   This project requires `nltk` and `tensorflow`. You can install them using pip:
   ```bash
   pip install nltk tensorflow
   ```

3. **Download NLTK data:**
   The `data_preprocessing.py` script will attempt to download the `punkt` tokenizer if it's not already present. However, you can also download it manually:
   ```python
   import nltk
   nltk.download('punkt')
   ```

## Usage

To run the autocorrect system and see demonstrations of both N-gram and RNN models, execute the `autocorrect_system.py` script:

```bash
python autocorrect_system.py
```

The output will show next-word predictions and correction suggestions for predefined test cases using both models.

## Extending the System

- **Improve Spell Correction**: Integrate language model probabilities into the ranking of correction suggestions for more accurate results.
- **More Robust Evaluation**: Implement a comprehensive evaluation framework to measure the performance of both prediction and correction.
- **Advanced Preprocessing**: Explore techniques like stemming, lemmatization, or handling out-of-vocabulary words more effectively.
- **User Interface**: Develop a graphical user interface (GUI) or a web interface to interact with the autocorrect system.
- **Explore Other Models**: Experiment with different language models such as Transformers or more complex RNN architectures.