import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical
import numpy as np

class RNNLanguageModel:
    def __init__(self, vocab_size, embedding_dim, lstm_units, max_sequence_len):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        self.max_sequence_len = max_sequence_len
        self.model = self._build_model()
        self.tokenizer = None # Will be initialized during data preparation

    def _build_model(self):
        model = Sequential([
            Embedding(self.vocab_size, self.embedding_dim, input_length=self.max_sequence_len-1),
            LSTM(self.lstm_units),
            Dense(self.vocab_size, activation='softmax')
        ])
        model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
        return model

    def prepare_data(self, corpus_string):
        self.tokenizer = Tokenizer(num_words=self.vocab_size, oov_token='<unk>')
        self.tokenizer.fit_on_texts([corpus_string])

        input_sequences = []
        for line in corpus_string.split('.'): # Split by sentence for better sequence generation
            token_list = self.tokenizer.texts_to_sequences([line])[0]
            for i in range(1, len(token_list)):
                n_gram_sequence = token_list[:i+1]
                input_sequences.append(n_gram_sequence)

        X, y = [], []
        for i in input_sequences:
            if len(i) > self.max_sequence_len:
                continue # Skip sequences longer than max_sequence_len
            X.append(i[:-1])
            y.append(i[-1])

        X = tf.keras.preprocessing.sequence.pad_sequences(X, maxlen=self.max_sequence_len-1, padding='pre')
        y = to_categorical(y, num_classes=self.vocab_size)

        return X, y

    def train(self, X, y, epochs=50, batch_size=32):
        self.model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=1)

    def predict_next_word(self, seed_text, num_words=1):
        if not self.tokenizer:
            raise ValueError("Tokenizer not initialized. Call prepare_data first.")

        for _ in range(num_words):
            token_list = self.tokenizer.texts_to_sequences([seed_text])[0]
            token_list = tf.keras.preprocessing.sequence.pad_sequences([token_list], maxlen=self.max_sequence_len-1, padding='pre')
            predicted_probs = self.model.predict(token_list, verbose=0)[0]
            predicted_word_index = np.argmax(predicted_probs)

            output_word = ""
            for word, index in self.tokenizer.word_index.items():
                if index == predicted_word_index:
                    output_word = word
                    break
            seed_text += " " + output_word
        return seed_text

    def evaluate(self, test_text_string):
        if not self.tokenizer:
            raise ValueError("Tokenizer not initialized. Call prepare_data first.")

        from data_preprocessing import preprocess_text
        tokenized_test = preprocess_text(test_text_string)
        correct_predictions = 0
        total_predictions = 0

        for i in range(self.max_sequence_len - 1, len(tokenized_test)):
            context_words = tokenized_test[i - (self.max_sequence_len - 1):i]
            actual_next_word = tokenized_test[i]

            seed_text = " ".join(context_words)
            predicted_sentence = self.predict_next_word(seed_text, num_words=1)
            predicted_word = predicted_sentence.split()[-1]

            if predicted_word == actual_next_word:
                correct_predictions += 1
            total_predictions += 1
        
        if total_predictions == 0:
            return 0.0
        return correct_predictions / total_predictions

if __name__ == "__main__":
    from data_preprocessing import preprocess_text

    corpus_text = "The quick brown fox jumps over the lazy dog. The quick brown cat sleeps under the table. The quick brown fox is fast."
    tokenized_corpus = preprocess_text(corpus_text)

    # Example usage with a small vocabulary and sequence length
    vocab_size = 100 # Adjust based on your corpus
    embedding_dim = 10
    lstm_units = 50
    max_sequence_len = 5 # Max number of words in a sequence for prediction

    rnn_model = RNNLanguageModel(vocab_size, embedding_dim, lstm_units, max_sequence_len)

    # Split data for training and testing
    corpus_string = " ".join(tokenized_corpus)
    words = corpus_string.split()
    train_size = int(len(words) * 0.8)
    train_text = " ".join(words[:train_size])
    test_text = " ".join(words[train_size:])

    X, y = rnn_model.prepare_data(train_text) # Prepare data using training text

    print("\nTraining RNN Model...")
    rnn_model.train(X, y, epochs=10, batch_size=1) # Set verbose to 0 for cleaner output

    print("\nRNN Model Predictions:")
    seed_text = "the quick brown"
    predicted_sentence = rnn_model.predict_next_word(seed_text, num_words=2)
    print(f"Seed text: {seed_text}, Predicted sentence: {predicted_sentence}")

    # Evaluate RNN model
    rnn_accuracy = rnn_model.evaluate(test_text)
    print(f"RNN Model Accuracy: {rnn_accuracy:.2f}")