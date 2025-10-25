import nltk
from nltk.tokenize import word_tokenize

def preprocess_text(text):
    """
    Tokenizes and lowercases the input text.
    """
    # Download the 'punkt' tokenizer if not already downloaded
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')

    tokens = word_tokenize(text)
    tokens = [word.lower() for word in tokens]
    return tokens

def edit_distance(s1, s2):
    if len(s1) > len(s2):
        s1, s2 = s2, s1

    distances = range(len(s1) + 1)
    for i2, c2 in enumerate(s2):
        new_distances = [i2 + 1]
        for i1, c1 in enumerate(s1):
            if c1 == c2:
                new_distances.append(distances[i1])
            else:
                new_distances.append(1 + min((distances[i1], distances[i1 + 1], new_distances[-1])))
        distances = new_distances
    return distances[-1]

if __name__ == "__main__":
    sample_text = "This is a Sample Sentence for Preprocessing."
    processed_tokens = preprocess_text(sample_text)
    print(f"Original text: {sample_text}")
    print(f"Processed tokens: {processed_tokens}")

    # Test edit_distance
    word1 = "kitten"
    word2 = "sitting"
    dist = edit_distance(word1, word2)
    print(f"\nEdit distance between '{word1}' and '{word2}': {dist}")

    word3 = "flaw"
    word4 = "lawn"
    dist = edit_distance(word3, word4)
    print(f"Edit distance between '{word3}' and '{word4}': {dist}")