
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os

# Residual Block
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + identity
        return self.relu(out)


# Correct Residual CNN architecture
class ResidualCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.initial = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.residual1 = ResidualBlock(32)
        self.pool1 = nn.MaxPool2d(2)

        self.conv = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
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
        return self.classifier(x)


# Load trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ResidualCNN().to(device)

model.load_state_dict(
    torch.load("models/residual_cnn.pth", map_location=device)
)

model.eval()

# Load CIFAR-10 test image
transform = transforms.ToTensor()

test_dataset = torchvision.datasets.CIFAR10(
    root="./dataset",
    train=False,
    download=False,
    transform=transform
)

image, label = test_dataset[0]
input_image = image.unsqueeze(0).to(device)

class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# Capture feature maps
activations = {}

def save_activation(name):
    def hook(module, inputs, output):
        activations[name] = output.detach().cpu()
    return hook

model.initial.register_forward_hook(save_activation("Initial Layer"))
model.residual1.register_forward_hook(save_activation("Residual Block 1"))
model.conv.register_forward_hook(save_activation("Convolution Layer 2"))
model.residual2.register_forward_hook(save_activation("Residual Block 2"))

with torch.no_grad():
    prediction = model(input_image)

predicted_class = prediction.argmax(dim=1).item()

# Plot feature maps
fig, axes = plt.subplots(4, 9, figsize=(15, 9))

layers = [
    "Initial Layer",
    "Residual Block 1",
    "Convolution Layer 2",
    "Residual Block 2"
]

for row, layer in enumerate(layers):
    feature_maps = activations[layer][0]

    axes[row, 0].text(
        0.5, 0.5, layer,
        ha="center", va="center",
        rotation=90
    )
    axes[row, 0].axis("off")

    for col in range(8):
        axes[row, col + 1].imshow(
            feature_maps[col],
            cmap="viridis"
        )
        axes[row, col + 1].axis("off")

plt.suptitle(
    f"Feature Maps | Actual: {class_names[label]} | "
    f"Predicted: {class_names[predicted_class]}"
)

plt.tight_layout()

os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/feature_maps.png", dpi=300)
plt.show()

print("Feature map visualization saved successfully!")
print("Actual class:", class_names[label])
print("Predicted class:", class_names[predicted_class])
