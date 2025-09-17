import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

# ---------------------
# Config
# ---------------------
data_dir = "data/train"
batch_size = 8
epochs = 5   # small, ~10 min CPU training
lr = 1e-4
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ---------------------
# Data
# ---------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

dataset = datasets.ImageFolder(data_dir, transform=transform)

# Train/val split (80/20)
val_size = int(0.2 * len(dataset))
train_size = len(dataset) - val_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)

print(f"Found {len(train_dataset)} training images and {len(val_dataset)} validation images.")

# ---------------------
# Model
# ---------------------
model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)  # 2 classes: real/fake
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

# ---------------------
# Training
# ---------------------
best_acc = 0.0
for epoch in range(epochs):
    # ---- Training ----
    model.train()
    total_loss = 0
    correct = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels).item()

    train_acc = correct / len(train_dataset)
    avg_loss = total_loss / len(train_loader)

    # ---- Validation ----
    model.eval()
    val_correct = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, preds = torch.max(outputs, 1)
            val_correct += torch.sum(preds == labels).item()
    val_acc = val_correct / len(val_dataset)

    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_loss:.4f} | "
          f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    # ---- Save best model ----
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "models/deepfake_detector.pth")
        print("✅ Best model updated and saved!")

print("Training complete.")