
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torch.utils.data import DataLoader, Subset
import os

# 1. Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 2. Image transformation
weights = MobileNet_V2_Weights.DEFAULT

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 3. Load CIFAR-10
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

# 4. Select same subsets as frozen experiment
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

# 5. Load pretrained MobileNetV2
model = mobilenet_v2(weights=weights)

# Freeze all feature layers initially
for param in model.features.parameters():
    param.requires_grad = False

# Unfreeze selected final feature blocks
for param in model.features[14:].parameters():
    param.requires_grad = True

# Replace classifier for 10 classes
model.classifier[1] = nn.Linear(
    model.last_channel, 10
)

model = model.to(device)

# 6. Loss and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.0001
)

# 7. Training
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

# 8. Testing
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

print(f"\nPartial Fine-Tuning Test Accuracy: {accuracy:.2f}%")

# 9. Save model
os.makedirs("models", exist_ok=True)

torch.save(
    model.state_dict(),
    "models/partial_finetuned_mobilenet.pth"
)

print("Partial fine-tuned model saved successfully.")
