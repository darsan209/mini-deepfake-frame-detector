import torch
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = models.efficientnet_b0(pretrained=True)
model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)
model.load_state_dict(torch.load("models/deepfake_detector.pth", map_location=device))
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Grad-CAM hooks
features = None
def forward_hook(module, input, output):
    global features
    features = output

model.features[-1].register_forward_hook(forward_hook)

def grad_cam(img_path, output_path):
    img = Image.open(img_path).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(device)

    output = model(img_t)
    pred_class = output.argmax(dim=1)

    model.zero_grad()
    class_loss = output[0, pred_class]
    class_loss.backward()

    grads = model.features[-1].grad
    pooled_grads = torch.mean(grads, dim=[0, 2, 3])
    features_data = features[0].detach()

    for i in range(features_data.shape[0]):
        features_data[i, :, :] *= pooled_grads[i]

    heatmap = features_data.mean(dim=0).cpu().numpy()
    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap)

    img_np = np.array(img)
    heatmap = cv2.resize(heatmap, (img_np.shape[1], img_np.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255*heatmap), cv2.COLORMAP_JET)
    superimposed_img = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, cv2.cvtColor(superimposed_img, cv2.COLOR_RGB2BGR))
    print(f"Saved Grad-CAM to {output_path}")

# Example
for f in os.listdir("data/train/real")[:2]:  # first 2 images for demo
    grad_cam(os.path.join("data/train/real", f), os.path.join("outputs/gradcam", f))