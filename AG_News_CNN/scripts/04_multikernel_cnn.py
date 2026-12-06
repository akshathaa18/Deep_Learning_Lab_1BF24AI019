
from pathlib import Path
import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
EMBEDDING_DIM = 100
NUM_FILTERS = 128
NUM_CLASSES = 4
KERNEL_SIZES = [3, 4, 5]

BATCH_SIZE = 256
EPOCHS = 5
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


class MultiKernelCNN(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            EMBEDDING_DIM,
            padding_idx=0
        )

        self.convolutions = nn.ModuleList([
            nn.Conv1d(
                in_channels=EMBEDDING_DIM,
                out_channels=NUM_FILTERS,
                kernel_size=size
            )
            for size in KERNEL_SIZES
        ])

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

        self.classifier = nn.Linear(
            NUM_FILTERS * len(KERNEL_SIZES),
            NUM_CLASSES
        )

    def forward(self, x):
        # [batch, sequence_length]
        embedded = self.embedding(x)

        # Conv1d expects [batch, channels, sequence_length]
        embedded = embedded.transpose(1, 2)

        pooled_features = []

        for convolution in self.convolutions:
            feature = self.relu(convolution(embedded))

            # Global max pooling
            pooled = torch.max(feature, dim=2).values

            pooled_features.append(pooled)

        # Combine all three kernel features
        combined = torch.cat(pooled_features, dim=1)

        combined = self.dropout(combined)

        return self.classifier(combined)


def main():
    print("=" * 60)
    print("       MULTI-KERNEL 1D CNN - AG NEWS")
    print("=" * 60)

    print("\nLoading processed data...")

    with open(DATA_DIR / "ag_news_processed.json", "r") as file:
        data = json.load(file)

    with open(DATA_DIR / "vocabulary.json", "r") as file:
        vocabulary = json.load(file)

    x_train = torch.tensor(
        data["train_sequences"], dtype=torch.long
    )
    y_train = torch.tensor(
        data["train_labels"], dtype=torch.long
    )

    x_test = torch.tensor(
        data["test_sequences"], dtype=torch.long
    )
    y_test = torch.tensor(
        data["test_labels"], dtype=torch.long
    )

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        TensorDataset(x_test, y_test),
        batch_size=BATCH_SIZE
    )

    print("Vocabulary size:", len(vocabulary))
    print("Training samples:", len(x_train))
    print("Testing samples:", len(x_test))
    print("Device:", DEVICE)
    print("Kernel sizes:", KERNEL_SIZES)

    model = MultiKernelCNN(len(vocabulary)).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("\nStarting training...")

    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_accuracy = 100 * correct / total
        average_loss = total_loss / len(train_loader)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {average_loss:.4f} "
            f"Accuracy: {train_accuracy:.2f}%"
        )

    print("\nEvaluating on test data...")

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(inputs)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    test_accuracy = 100 * correct / total

    print(f"\nMulti-Kernel CNN Test Accuracy: {test_accuracy:.2f}%")

    model_path = MODEL_DIR / "multikernel_cnn.pth"
    torch.save(model.state_dict(), model_path)

    results = {
        "model": "Multi-Kernel 1D CNN",
        "kernel_sizes": KERNEL_SIZES,
        "test_accuracy": round(test_accuracy, 2),
        "epochs": EPOCHS
    }

    with open(OUTPUT_DIR / "multikernel_results.json", "w") as file:
        json.dump(results, file, indent=4)

    print("\nModel saved:", model_path)
    print("Results saved:", OUTPUT_DIR / "multikernel_results.json")

    print("\n" + "=" * 60)
    print("       MULTI-KERNEL CNN COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
