from ngram_model import NgramLanguageModel
from rnn_model import RNNLanguageModel
from data_preprocessing import preprocess_text, edit_distance

class AutocorrectSystem:
    def __init__(self, model, n, vocabulary=None):
        self.model = model
        self.n = n
        self.vocabulary = vocabulary if vocabulary is not None else set()

    def predict_next_word(self, words):
        if not words:
            return []
        
        if isinstance(self.model, NgramLanguageModel):
            context = tuple(words[-(self.n - 1):])
            return self.model.predict_next_word(context)
        elif isinstance(self.model, RNNLanguageModel):
            # For RNN, we need to prepare the seed text and use the RNN model's predict_next_word
            seed_text = " ".join(words)
            predicted_sentence = self.model.predict_next_word(seed_text, num_words=1)
            predicted_word = predicted_sentence.split()[-1]
            # The RNN model returns a single predicted word, so we wrap it in a list with a dummy probability
            return [(predicted_word, 1.0)] if predicted_word else []
        else:
            return []

    def _generate_edits(self, word, edits=1):
        letters = 'abcdefghijklmnopqrstuvwxyz'
        splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
        deletes = [L + R[1:] for L, R in splits if R]
        transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
        replaces = [L + c + R[1:] for L, R in splits if R for c in letters]
        inserts = [L + c + R for L, R in splits for c in letters]
        
        if edits == 1:
            return set(deletes + transposes + replaces + inserts)
        elif edits == 2:
            return set(e2 for e1 in self._generate_edits(word, edits=1) for e2 in self._generate_edits(e1, edits=1))
        return set()

    def suggest_corrections(self, word, max_distance=2, top_n=5):
        candidates = set()
        for dist in range(1, max_distance + 1):
            candidates.update(self._generate_edits(word, edits=dist))
        
        valid_candidates = [c for c in candidates if c in self.vocabulary]
        
        if not valid_candidates:
            return [word] # Return original word if no valid candidates

        # Rank candidates using the language model (simplified for now)
        # For a more robust solution, we would integrate the model's probability scores
        # For now, we'll just sort by edit distance and then alphabetically
        ranked_candidates = sorted(valid_candidates, key=lambda x: (edit_distance(word, x), x))
        
        return ranked_candidates[:top_n]

if __name__ == "__main__":
    from data_preprocessing import preprocess_text, edit_distance
    from ngram_model import NgramLanguageModel
    from rnn_model import RNNLanguageModel

    corpus_text = "The quick brown fox jumps over the lazy dog. The quick brown cat sleeps under the table."
    tokenized_corpus = preprocess_text(corpus_text)

    # --- N-gram Model Demonstration ---
    print("\n--- N-gram Autocorrect System Test Cases ---")
    trigram_model = NgramLanguageModel(n=3)
    trigram_model.train(tokenized_corpus)
    
    # Create vocabulary from the corpus for correction suggestions
    vocabulary = set(tokenized_corpus)
    autocorrect_ngram = AutocorrectSystem(trigram_model, trigram_model.n, vocabulary=vocabulary)

    test_sentences_ngram = [
        "the quick brown",
        "jumps over the",
        "the quick cat",
        "brown fox jumps",
        "lazy dog the"
    ]

    for sentence in test_sentences_ngram:
        words = sentence.split()
        predictions = autocorrect_ngram.predict_next_word(words)
        print(f"Input: '{sentence}' -> Next word predictions: {predictions}")

    print("\nSuggestions (N-gram):")
    print(f"'quik' -> {autocorrect_ngram.suggest_corrections('quik')}")
    print(f"'brwn' -> {autocorrect_ngram.suggest_corrections('brwn')}")

    # --- RNN Model Demonstration ---
    print("\n--- RNN Autocorrect System Test Cases ---")
    
    # Prepare data for RNN
    corpus_string = " ".join(tokenized_corpus)
    words_in_corpus = corpus_string.split()
    unique_words = sorted(list(set(words_in_corpus)))
    vocab_size = len(unique_words) + 1 # +1 for OOV token
    max_sequence_len = 5 # This should be determined based on your data, for now a fixed value

    rnn_model_instance = RNNLanguageModel(vocab_size=vocab_size, embedding_dim=64, lstm_units=128, max_sequence_len=max_sequence_len)
    rnn_model_instance.model.build(input_shape=(None, max_sequence_len - 1)) # Build the model with a dummy input shape
    rnn_model_instance.model.summary()

    # Split data for training and testing for RNN
    train_size_rnn = int(len(words_in_corpus) * 0.8)
    train_text_rnn = " ".join(words_in_corpus[:train_size_rnn])
    test_text_rnn = " ".join(words_in_corpus[train_size_rnn:])

    X_rnn, y_rnn = rnn_model_instance.prepare_data(train_text_rnn) # Prepare data using training text

    print("\nTraining RNN Model...")
    rnn_model_instance.train(X_rnn, y_rnn, epochs=10, batch_size=1) # Set verbose to 0 for cleaner output
    
    autocorrect_rnn = AutocorrectSystem(rnn_model_instance, n=max_sequence_len, vocabulary=vocabulary) # n here is conceptual for context window

    test_sentences_rnn = [
        "the quick brown",
        "jumps over the",
        "the quick cat"
    ]

    for sentence in test_sentences_rnn:
        words = sentence.split()
        predictions = autocorrect_rnn.predict_next_word(words)
        print(f"Input: '{sentence}' -> Next word predictions: {predictions}")

    print("\nSuggestions (RNN):")
    print(f"'quik' -> {autocorrect_rnn.suggest_corrections('quik')}")
    print(f"'brwn' -> {autocorrect_rnn.suggest_corrections('brwn')}")