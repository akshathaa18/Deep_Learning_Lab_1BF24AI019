
import json
import re
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from datasets import load_from_disk


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = BASE_DIR / "dataset" / "ag_news"
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

WORD_EMBEDDING_DIM = 100
CHAR_EMBEDDING_DIM = 32

NUM_FILTERS = 64
NUM_CLASSES = 4

MAX_CHAR_LENGTH = 300

BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 0.001

KERNEL_SIZES = [3, 4, 5]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# CHARACTER PROCESSING
# --------------------------------------------------

def clean_char_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text


def build_character_vocabulary(texts):

    characters = sorted(
        set(
            "".join(
                clean_char_text(text)
                for text in texts
            )
        )
    )

    vocabulary = {
        "<PAD>": 0,
        "<UNK>": 1
    }

    for character in characters:
        if character not in vocabulary:
            vocabulary[character] = len(vocabulary)

    return vocabulary


def encode_characters(text, vocabulary):

    text = clean_char_text(text)

    sequence = [
        vocabulary.get(character, 1)
        for character in text[:MAX_CHAR_LENGTH]
    ]

    sequence += [
        0
    ] * (MAX_CHAR_LENGTH - len(sequence))

    return sequence


# --------------------------------------------------
# ABLATION CNN MODEL
# --------------------------------------------------

class AblationCNN(nn.Module):

    def __init__(
        self,
        word_vocab_size,
        char_vocab_size,
        use_word=True,
        use_char=True
    ):

        super().__init__()

        self.use_word = use_word
        self.use_char = use_char

        # WORD BRANCH

        if self.use_word:

            self.word_embedding = nn.Embedding(
                word_vocab_size,
                WORD_EMBEDDING_DIM,
                padding_idx=0
            )

            self.word_convolutions = nn.ModuleList([
                nn.Conv1d(
                    WORD_EMBEDDING_DIM,
                    NUM_FILTERS,
                    kernel_size
                )
                for kernel_size in KERNEL_SIZES
            ])

        # CHARACTER BRANCH

        if self.use_char:

            self.char_embedding = nn.Embedding(
                char_vocab_size,
                CHAR_EMBEDDING_DIM,
                padding_idx=0
            )

            self.char_convolutions = nn.ModuleList([
                nn.Conv1d(
                    CHAR_EMBEDDING_DIM,
                    NUM_FILTERS,
                    kernel_size
                )
                for kernel_size in KERNEL_SIZES
            ])

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

        number_of_branches = int(use_word) + int(use_char)

        total_features = (
            NUM_FILTERS * len(KERNEL_SIZES) * number_of_branches
        )

        self.classifier = nn.Sequential(
            nn.Linear(total_features, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, NUM_CLASSES)
        )

    def extract_features(self, embedded, convolutions):

        embedded = embedded.transpose(1, 2)

        features = []

        for convolution in convolutions:

            output = self.relu(convolution(embedded))

            pooled = torch.max(output, dim=2).values

            features.append(pooled)

        return torch.cat(features, dim=1)

    def forward(self, word_input, char_input):

        features = []

        # WORD FEATURES

        if self.use_word:

            word_embedded = self.word_embedding(word_input)

            word_features = self.extract_features(
                word_embedded,
                self.word_convolutions
            )

            features.append(word_features)

        # CHARACTER FEATURES

        if self.use_char:

            char_embedded = self.char_embedding(char_input)

            char_features = self.extract_features(
                char_embedded,
                self.char_convolutions
            )

            features.append(char_features)

        # FEATURE COMBINATION

        combined_features = torch.cat(
            features,
            dim=1
        )

        combined_features = self.dropout(combined_features)

        return self.classifier(combined_features)


# --------------------------------------------------
# TRAINING AND EVALUATION
# --------------------------------------------------

def train_and_evaluate(
    model_name,
    use_word,
    use_char,
    train_loader,
    test_loader,
    word_vocab_size,
    char_vocab_size
):

    print("\n" + "=" * 60)
    print("Training:", model_name)
    print("=" * 60)

    set_seed(42)

    model = AblationCNN(
        word_vocab_size,
        char_vocab_size,
        use_word,
        use_char
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # TRAINING

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for words, characters, labels in train_loader:

            words = words.to(DEVICE)
            characters = characters.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(words, characters)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        accuracy = 100 * correct / total
        average_loss = total_loss / len(train_loader)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {average_loss:.4f} "
            f"Accuracy: {accuracy:.2f}%"
        )

    # TESTING

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for words, characters, labels in test_loader:

            words = words.to(DEVICE)
            characters = characters.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(words, characters)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    test_accuracy = 100 * correct / total

    print(
        f"\n{model_name} Test Accuracy: "
        f"{test_accuracy:.2f}%"
    )

    # SAVE MODEL

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace("+", "plus")
    )

    model_path = MODEL_DIR / f"ablation_{safe_name}.pth"

    torch.save(model.state_dict(), model_path)

    print("Model saved:", model_path)

    return round(test_accuracy, 2)


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("             AG NEWS ABLATION STUDY")
    print("=" * 60)

    print("\nLoading processed dataset...")

    with open(
        PROCESSED_DIR / "ag_news_processed.json",
        "r"
    ) as file:

        processed = json.load(file)

    with open(
        PROCESSED_DIR / "vocabulary.json",
        "r"
    ) as file:

        word_vocabulary = json.load(file)

    print("Loading original AG News articles...")

    dataset = load_from_disk(str(DATASET_DIR))

    train_texts = list(dataset["train"]["text"])
    test_texts = list(dataset["test"]["text"])

    # BUILD CHARACTER VOCABULARY

    print("\nBuilding character vocabulary...")

    char_vocabulary = build_character_vocabulary(
        train_texts
    )

    print(
        "Character vocabulary size:",
        len(char_vocabulary)
    )

    # ENCODE CHARACTER DATA

    print("\nEncoding character sequences...")

    train_chars = [
        encode_characters(text, char_vocabulary)
        for text in train_texts
    ]

    test_chars = [
        encode_characters(text, char_vocabulary)
        for text in test_texts
    ]

    # WORD INPUTS

    x_train_word = torch.tensor(
        processed["train_sequences"],
        dtype=torch.long
    )

    x_test_word = torch.tensor(
        processed["test_sequences"],
        dtype=torch.long
    )

    # CHARACTER INPUTS

    x_train_char = torch.tensor(
        train_chars,
        dtype=torch.long
    )

    x_test_char = torch.tensor(
        test_chars,
        dtype=torch.long
    )

    # LABELS

    y_train = torch.tensor(
        processed["train_labels"],
        dtype=torch.long
    )

    y_test = torch.tensor(
        processed["test_labels"],
        dtype=torch.long
    )

    # DATA LOADERS

    train_dataset = TensorDataset(
        x_train_word,
        x_train_char,
        y_train
    )

    test_dataset = TensorDataset(
        x_test_word,
        x_test_char,
        y_test
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(42)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=train_generator
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("\nDataset information:")
    print("Training samples:", len(y_train))
    print("Testing samples:", len(y_test))
    print("Word vocabulary:", len(word_vocabulary))
    print("Character vocabulary:", len(char_vocabulary))
    print("Device:", DEVICE)

    # RUN THREE EXPERIMENTS

    results = {}

    results["Word Only"] = train_and_evaluate(
        "Word Only",
        True,
        False,
        train_loader,
        test_loader,
        len(word_vocabulary),
        len(char_vocabulary)
    )

    results["Character Only"] = train_and_evaluate(
        "Character Only",
        False,
        True,
        train_loader,
        test_loader,
        len(word_vocabulary),
        len(char_vocabulary)
    )

    results["Word + Character"] = train_and_evaluate(
        "Word + Character",
        True,
        True,
        train_loader,
        test_loader,
        len(word_vocabulary),
        len(char_vocabulary)
    )

    # SAVE RESULTS

    results_data = {
        "experiment": "AG News Character-Word Ablation Study",
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "kernel_sizes": KERNEL_SIZES,
        "test_accuracy": results
    }

    results_path = OUTPUT_DIR / "ablation_results.json"

    with open(results_path, "w") as file:

        json.dump(
            results_data,
            file,
            indent=4
        )

    # CREATE COMPARISON GRAPH

    plt.figure(figsize=(9, 6))

    names = list(results.keys())
    accuracies = list(results.values())

    bars = plt.bar(names, accuracies)

    plt.title("AG News Ablation Study")
    plt.xlabel("Model Configuration")
    plt.ylabel("Test Accuracy (%)")
    plt.ylim(0, 100)

    for bar, accuracy in zip(bars, accuracies):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{accuracy:.2f}%",
            ha="center"
        )

    plt.tight_layout()

    graph_path = OUTPUT_DIR / "ablation_comparison.png"

    plt.savefig(graph_path, dpi=300)

    plt.close()

    # FINAL SUMMARY

    print("\n" + "=" * 60)
    print("             ABLATION STUDY RESULTS")
    print("=" * 60)

    for name, accuracy in results.items():

        print(f"{name}: {accuracy:.2f}%")

    print("\nResults saved:", results_path)
    print("Comparison graph saved:", graph_path)

    print("\n" + "=" * 60)
    print("          ABLATION STUDY COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
