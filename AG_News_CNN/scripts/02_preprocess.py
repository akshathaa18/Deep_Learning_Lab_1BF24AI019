
from pathlib import Path
import re
import json
from collections import Counter

from datasets import load_from_disk

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset" / "ag_news"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed"

MAX_VOCAB_SIZE = 20000
MAX_SEQUENCE_LENGTH = 100
MIN_FREQUENCY = 2

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def clean_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


def build_vocabulary(train_texts):
    counter = Counter()

    for article in train_texts:
        counter.update(clean_text(article))

    vocabulary = {
        PAD_TOKEN: 0,
        UNK_TOKEN: 1
    }

    for word, frequency in counter.most_common(MAX_VOCAB_SIZE):
        if frequency >= MIN_FREQUENCY:
            if word not in vocabulary:
                vocabulary[word] = len(vocabulary)

    return vocabulary


def encode_text(text, vocabulary):
    tokens = clean_text(text)

    sequence = [
        vocabulary.get(word, vocabulary[UNK_TOKEN])
        for word in tokens[:MAX_SEQUENCE_LENGTH]
    ]

    sequence += [vocabulary[PAD_TOKEN]] * (
        MAX_SEQUENCE_LENGTH - len(sequence)
    )

    return sequence


def main():
    print("=" * 60)
    print("       AG NEWS TEXT PREPROCESSING")
    print("=" * 60)

    print("\nLoading saved dataset...")
    dataset = load_from_disk(str(DATASET_DIR))

    train_texts = list(dataset["train"]["text"])
    test_texts = list(dataset["test"]["text"])

    train_labels = list(dataset["train"]["label"])
    test_labels = list(dataset["test"]["label"])

    print("Training samples:", len(train_texts))
    print("Testing samples:", len(test_texts))

    print("\nBuilding vocabulary...")
    vocabulary = build_vocabulary(train_texts)
    print("Vocabulary size:", len(vocabulary))

    print("\nEncoding training articles...")
    train_sequences = [
        encode_text(text, vocabulary)
        for text in train_texts
    ]

    print("Encoding testing articles...")
    test_sequences = [
        encode_text(text, vocabulary)
        for text in test_texts
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    processed_data = {
        "train_sequences": train_sequences,
        "train_labels": train_labels,
        "test_sequences": test_sequences,
        "test_labels": test_labels
    }

    print("\nSaving processed data...")

    with open(OUTPUT_DIR / "ag_news_processed.json", "w") as file:
        json.dump(processed_data, file)

    with open(OUTPUT_DIR / "vocabulary.json", "w") as file:
        json.dump(vocabulary, file)

    print("\nSample encoded sequence:")
    print(train_sequences[0][:20])

    print("\nVocabulary size:", len(vocabulary))
    print("Training sequences:", len(train_sequences))
    print("Testing sequences:", len(test_sequences))

    print("\nSaved files:")
    print("ag_news_processed.json")
    print("vocabulary.json")

    print("\n" + "=" * 60)
    print("       PREPROCESSING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
