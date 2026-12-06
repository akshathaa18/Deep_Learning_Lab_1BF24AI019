
from pathlib import Path
import json
import re
import string

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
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
# TEXT PROCESSING
# --------------------------------------------------

def clean_char_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text


def build_character_vocabulary(texts):
    characters = sorted(
        set("".join(clean_char_text(text) for text in texts))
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

    sequence += [0] * (MAX_CHAR_LENGTH - len(sequence))

    return sequence


# --------------------------------------------------
# MODEL
# --------------------------------------------------

class CharacterWordFusionCNN(nn.Module):

    def __init__(self, word_vocab_size, char_vocab_size):
        super().__init__()

        # WORD BRANCH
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

        # FEATURE FUSION
        total_features = NUM_FILTERS * (
            len(KERNEL_SIZES) * 2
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

        # Extract word-level features
        word_embedded = self.word_embedding(word_input)

        word_features = self.extract_features(
            word_embedded,
            self.word_convolutions
        )

        # Extract character-level features
        char_embedded = self.char_embedding(char_input)

        char_features = self.extract_features(
            char_embedded,
            self.char_convolutions
        )

        # Combine word and character features
        combined_features = torch.cat(
            [word_features, char_features],
            dim=1
        )

        combined_features = self.dropout(combined_features)

        return self.classifier(combined_features)


# --------------------------------------------------
# MAIN TRAINING FUNCTION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("       CHARACTER-WORD FEATURE FUSION")
    print("=" * 60)

    print("\nLoading processed word sequences...")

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

    print("Building character vocabulary...")

    char_vocabulary = build_character_vocabulary(
        train_texts
    )

    print("Character vocabulary size:", len(char_vocabulary))

    # Convert character sequences into integer tensors
    print("\nEncoding character sequences...")

    train_chars = [
        encode_characters(text, char_vocabulary)
        for text in train_texts
    ]

    test_chars = [
        encode_characters(text, char_vocabulary)
        for text in test_texts
    ]

    # WORD DATA
    x_train_word = torch.tensor(
        processed["train_sequences"],
        dtype=torch.long
    )

    x_test_word = torch.tensor(
        processed["test_sequences"],
        dtype=torch.long
    )

    # CHARACTER DATA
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

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE
    )

    print("\nDataset information:")
    print("Training samples:", len(y_train))
    print("Testing samples:", len(y_test))
    print("Word vocabulary:", len(word_vocabulary))
    print("Character vocabulary:", len(char_vocabulary))
    print("Device:", DEVICE)

    # MODEL
    model = CharacterWordFusionCNN(
        len(word_vocabulary),
        len(char_vocabulary)
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # TRAINING
    print("\nStarting training...")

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
    print("\nEvaluating on test data...")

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
        f"\nCharacter-Word Fusion Test Accuracy: "
        f"{test_accuracy:.2f}%"
    )

    # SAVE MODEL
    model_path = MODEL_DIR / "character_word_fusion.pth"

    torch.save(model.state_dict(), model_path)

    # SAVE CHARACTER VOCABULARY
    with open(
        PROCESSED_DIR / "character_vocabulary.json",
        "w"
    ) as file:
        json.dump(char_vocabulary, file, indent=4)

    # SAVE RESULTS
    results = {
        "model": "Character-Word Feature Fusion CNN",
        "word_vocabulary_size": len(word_vocabulary),
        "character_vocabulary_size": len(char_vocabulary),
        "kernel_sizes": KERNEL_SIZES,
        "test_accuracy": round(test_accuracy, 2),
        "epochs": EPOCHS
    }

    with open(
        OUTPUT_DIR / "fusion_results.json",
        "w"
    ) as file:
        json.dump(results, file, indent=4)

    print("\nModel saved:", model_path)

    print(
        "Character vocabulary saved successfully."
    )

    print(
        "Results saved:",
        OUTPUT_DIR / "fusion_results.json"
    )

    print("\n" + "=" * 60)
    print("       CHARACTER-WORD FUSION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
