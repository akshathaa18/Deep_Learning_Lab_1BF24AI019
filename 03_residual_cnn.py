
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import os

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# Dataset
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

# Same reproducible subset indices as Plain CNN
generator = torch.Generator().manual_seed(42)

train_indices = torch.randperm(
    len(train_data), generator=generator
)[:5000]

test_indices = torch.randperm(
    len(test_data), generator=generator
)[:1000]

train_data = Subset(train_data, train_indices.tolist())
test_data = Subset(test_data, test_indices.tolist())

train_loader = DataLoader(
    train_data, batch_size=64, shuffle=True
)

test_loader = DataLoader(
    test_data, batch_size=64, shuffle=False
)


# Residual Block
class ResidualBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels, channels,
            kernel_size=3, padding=1
        )

        self.bn1 = nn.BatchNorm2d(channels)

        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            channels, channels,
            kernel_size=3, padding=1
        )

        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):

        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # Residual connection
        out = out + identity

        out = self.relu(out)

        return out


# Residual CNN
class ResidualCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.initial = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.residual1 = ResidualBlock(32)

        self.pool1 = nn.MaxPool2d(2)

        self.conv = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        self.residual2 = ResidualBlock(64)

        self.pool2 = nn.MaxPool2d(2)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):

        x = self.initial(x)

        x = self.residual1(x)

        x = self.pool1(x)

        x = self.conv(x)

        x = self.residual2(x)

        x = self.pool2(x)

        x = self.classifier(x)

        return x


# Create model
model = ResidualCNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# Training
epochs = 5

train_losses = []

for epoch in range(epochs):

    model.train()

    running_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    train_losses.append(epoch_loss)

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {epoch_loss:.4f}"
    )


# Testing
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print("\nResidual CNN Test Accuracy: {:.2f}%".format(accuracy))


# Save model
os.makedirs("models", exist_ok=True)

torch.save(
    model.state_dict(),
    "models/residual_cnn.pth"
)

# Plot loss
os.makedirs("outputs", exist_ok=True)

plt.plot(range(1, epochs + 1), train_losses, marker="o")

plt.xlabel("Epoch")
plt.ylabel("Training Loss")

plt.title("Residual CNN Training Loss")

plt.grid()

plt.savefig("outputs/residual_cnn_loss.png")

plt.show()
