
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import os

# 1. Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 2. CIFAR-10 dataset
transform = transforms.ToTensor()

train_data = torchvision.datasets.CIFAR10(
    root="./dataset",
    train=True,
    download=True,
    transform=transform
)

test_data = torchvision.datasets.CIFAR10(
    root="./dataset",
    train=False,
    download=True,
    transform=transform
)

# Same subset selection as Residual CNN
generator = torch.Generator().manual_seed(42)

train_indices = torch.randperm(
    len(train_data), generator=generator
)[:5000]

test_indices = torch.randperm(
    len(test_data), generator=generator
)[:1000]

train_subset = Subset(train_data, train_indices)
test_subset = Subset(test_data, test_indices)

train_loader = DataLoader(
    train_subset, batch_size=64, shuffle=True
)

test_loader = DataLoader(
    test_subset, batch_size=64, shuffle=False
)

# 3. Plain CNN model (no residual connections)
class PlainCNN(nn.Module):
    def __init__(self):
        super(PlainCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


model = PlainCNN().to(device)

# 4. Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 5. Training
epochs = 5
loss_history = []

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)
    loss_history.append(epoch_loss)

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {epoch_loss:.4f}"
    )

# 6. Testing
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print(f"\nPlain CNN Test Accuracy: {accuracy:.2f}%")

# 7. Save model and graph
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

torch.save(model.state_dict(), "models/plain_cnn.pth")

plt.figure(figsize=(8, 5))
plt.plot(range(1, epochs + 1), loss_history, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Plain CNN Training Loss")
plt.grid(True)
plt.savefig("outputs/plain_cnn_loss.png")
plt.show()

print("\nModel and loss graph saved successfully.")
