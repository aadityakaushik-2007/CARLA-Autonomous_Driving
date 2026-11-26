
import torch
import torch.nn as nn
import torch_directml

from torchvision.models.segmentation import deeplabv3_resnet50
from dataset import create_dataloaders

device = torch_directml.device()

print("Loading dataset...")

train_loader, val_loader, test_loader = create_dataloaders()

images, masks = next(iter(train_loader))

images = images.to(device)
masks = masks.to(device)

print("Image batch:", images.shape)
print("Mask batch:", masks.shape)

print("\nLoading DeepLabV3...")

model = deeplabv3_resnet50(
    weights=None,
    weights_backbone=None,
    num_classes=6
).to(device)

model.train()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0001
)

print("\nRunning training step...")

optimizer.zero_grad()

outputs = model(images)
predictions = outputs["out"]

loss = criterion(predictions, masks)

loss.backward()
optimizer.step()

print("\nTraining batch successful!")
print("Prediction shape:", predictions.shape)
print("Loss:", loss.item())
print("Device:", device)
