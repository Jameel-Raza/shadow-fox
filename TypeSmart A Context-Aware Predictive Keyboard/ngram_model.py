from collections import defaultdict, Counter
import random

class NgramLanguageModel:
    def __init__(self, n):
        self.n = n
        self.ngrams = defaultdict(Counter)
        self.context_counts = defaultdict(int)

    def train(self, tokenized_text):
        if len(tokenized_text) < self.n:
            return

        for i in range(len(tokenized_text) - self.n + 1):
            ngram = tuple(tokenized_text[i:i + self.n])
            context = ngram[:-1]
            next_word = ngram[-1]

            self.ngrams[context][next_word] += 1
            self.context_counts[context] += 1

    def predict_next_word(self, preceding_words):
        if len(preceding_words) < self.n - 1:
            return None  # Not enough context

        context = tuple(preceding_words[-(self.n - 1):])

        if context in self.ngrams:
            possible_next_words = self.ngrams[context]
            total_count = self.context_counts[context]
            
            # Calculate probabilities
            probabilities = {word: count / total_count for word, count in possible_next_words.items()}
            
            # Sort by probability in descending order
            sorted_predictions = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
            
            return sorted_predictions
        else:
            return None

    def evaluate(self, test_text):
        correct_predictions = 0
        total_predictions = 0

        from data_preprocessing import preprocess_text
        tokenized_test = preprocess_text(test_text)

        for i in range(len(tokenized_test) - self.n + 1):
            context = tuple(tokenized_test[i:i + self.n - 1])
            actual_next_word = tokenized_test[i + self.n - 1]

            predictions = self.predict_next_word(context)

            if predictions:
                # Assuming the top prediction is the chosen one
                predicted_word = predictions[0][0]
                if predicted_word == actual_next_word:
                    correct_predictions += 1
                total_predictions += 1
        
        if total_predictions == 0:
            return 0.0
        return correct_predictions / total_predictions

if __name__ == "__main__":
    # Example Usage:
    # First, let's assume we have a preprocessed text from data_preprocessing.py
    from data_preprocessing import preprocess_text

    corpus_text = "The quick brown fox jumps over the lazy dog. The quick brown cat sleeps under the table."
    tokenized_corpus = preprocess_text(corpus_text)

    # Split data for training and testing (for demonstration purposes)
    train_size = int(len(tokenized_corpus) * 0.8)
    train_data = tokenized_corpus[:train_size]
    test_data = tokenized_corpus[train_size:]

    # Train a bigram model (n=2)
    bigram_model = NgramLanguageModel(n=2)
    bigram_model.train(train_data)

    print("\nBigram Model Predictions:")
    # Predict next word for "the quick"
    predictions = bigram_model.predict_next_word(("the",))
    if predictions:
        print(f"Next word predictions for 'the': {predictions}")
    else:
        print("No predictions for 'the'")

    # Predict next word for "quick brown"
    predictions = bigram_model.predict_next_word(("quick",))
    if predictions:
        print(f"Next word predictions for 'quick': {predictions}")
    else:
        print("No predictions for 'quick'")

    # Evaluate bigram model
    bigram_accuracy = bigram_model.evaluate(" ".join(test_data))
    print(f"Bigram Model Accuracy: {bigram_accuracy:.2f}")

    # Train a trigram model (n=3)
    trigram_model = NgramLanguageModel(n=3)
    trigram_model.train(train_data)

    print("\nTrigram Model Predictions:")
    # Predict next word for "the quick brown"
    predictions = trigram_model.predict_next_word(("the", "quick"))
    if predictions:
        print(f"Next word predictions for 'the quick': {predictions}")
    else:
        print("No predictions for 'the quick'")

    # Predict next word for "quick brown fox"
    predictions = trigram_model.predict_next_word(("brown", "fox"))
    if predictions:
        print(f"Next word predictions for 'brown fox': {predictions}")
    else:
        print("No predictions for 'brown fox'")

    # Evaluate trigram model
    trigram_accuracy = trigram_model.evaluate(" ".join(test_data))
    print(f"Trigram Model Accuracy: {trigram_accuracy:.2f}")