
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torch.utils.data import DataLoader, Subset
import os

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# MobileNetV2 pretrained weights expect 224x224 images
weights = MobileNet_V2_Weights.DEFAULT

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load CIFAR-10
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

# Select subsets
generator = torch.Generator().manual_seed(42)

train_indices = torch.randperm(
    len(train_data), generator=generator
)[:2000]

test_indices = torch.randperm(
    len(test_data), generator=generator
)[:500]

train_subset = Subset(train_data, train_indices)
test_subset = Subset(test_data, test_indices)

train_loader = DataLoader(
    train_subset, batch_size=32, shuffle=True
)

test_loader = DataLoader(
    test_subset, batch_size=32, shuffle=False
)

# Load pretrained MobileNetV2
model = mobilenet_v2(weights=weights)

# Freeze all feature extraction layers
for param in model.features.parameters():
    param.requires_grad = False

# Replace final classifier for 10 CIFAR-10 classes
model.classifier[1] = nn.Linear(
    model.last_channel, 10
)

model = model.to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.classifier.parameters(),
    lr=0.001
)

# Training
epochs = 3

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {running_loss / len(train_loader):.4f}"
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

print(f"\nFrozen MobileNetV2 Test Accuracy: {accuracy:.2f}%")

# Save model
os.makedirs("models", exist_ok=True)

torch.save(
    model.state_dict(),
    "models/frozen_mobilenet.pth"
)

print("Frozen MobileNetV2 model saved successfully.")
