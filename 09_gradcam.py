
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import os

# 1. Residual Block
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


# 2. Residual CNN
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


# 3. Load trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ResidualCNN().to(device)

model.load_state_dict(
    torch.load("models/residual_cnn.pth", map_location=device)
)

model.eval()

# 4. Load CIFAR-10 test image
test_dataset = torchvision.datasets.CIFAR10(
    root="./dataset",
    train=False,
    download=False,
    transform=transforms.ToTensor()
)

image, actual_label = test_dataset[0]
input_image = image.unsqueeze(0).to(device)

class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# 5. Store activations and gradients
activations = {}
gradients = {}

def forward_hook(module, inputs, output):
    activations["value"] = output

    def backward_hook(grad):
        gradients["value"] = grad

    output.register_hook(backward_hook)


# Use the final residual block
model.residual2.register_forward_hook(forward_hook)

# 6. Forward pass
model.zero_grad()

input_image.requires_grad_(True)
prediction = model(input_image)

predicted_class = prediction.argmax(dim=1).item()

# 7. Backward pass
score = prediction[0, predicted_class]
score.backward()

# 8. Calculate Grad-CAM
feature_maps = activations["value"]
grads = gradients["value"]

weights = torch.mean(grads, dim=(2, 3), keepdim=True)

cam = torch.sum(weights * feature_maps, dim=1)
cam = F.relu(cam)

cam = F.interpolate(
    cam.unsqueeze(1),
    size=(32, 32),
    mode="bilinear",
    align_corners=False
)

cam = cam.squeeze().detach().cpu().numpy()

# Normalize heatmap
cam = cam - cam.min()
cam = cam / (cam.max() + 1e-8)

# 9. Display Grad-CAM
original = image.permute(1, 2, 0).numpy()

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(original)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(cam, cmap="jet")
plt.title("Grad-CAM Heatmap")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(original)
plt.imshow(cam, cmap="jet", alpha=0.45)
plt.title("Grad-CAM Overlay")
plt.axis("off")

plt.suptitle(
    f"Actual: {class_names[actual_label]} | "
    f"Predicted: {class_names[predicted_class]}"
)

plt.tight_layout()

# 10. Save result
os.makedirs("outputs", exist_ok=True)

plt.savefig("outputs/gradcam.png", dpi=300)
plt.show()

print("Grad-CAM visualization saved successfully!")
print("Actual class:", class_names[actual_label])
print("Predicted class:", class_names[predicted_class])
