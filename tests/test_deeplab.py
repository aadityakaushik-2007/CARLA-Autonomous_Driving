
import torch
import torchvision
import torch_directml

from torchvision.models.segmentation import deeplabv3_resnet50

# Device
device = torch_directml.device()

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("Device:", device)

# Create DeepLabV3 with 6 output classes
model = deeplabv3_resnet50(
    weights=None,
    weights_backbone=None,
    num_classes=6
)

model = model.to(device)
model.train()

print("\nModel loaded successfully.")

# Dummy input
images = torch.randn(
    4, 3, 240, 320,
    device=device
)

# Dummy segmentation masks
masks = torch.randint(
    0, 6,
    (4, 240, 320),
    device=device
)

# Optimizer and loss
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

criterion = torch.nn.CrossEntropyLoss()

print("\nTesting forward pass...")

optimizer.zero_grad()

outputs = model(images)

predictions = outputs["out"]

print("Output shape:", predictions.shape)

loss = criterion(predictions, masks)

print("Loss:", loss.item())

print("\nTesting backward pass...")

loss.backward()

optimizer.step()

print("Backward pass successful!")
print("Optimizer step successful!")

print("\nDeepLabV3 DirectML test completed.")
