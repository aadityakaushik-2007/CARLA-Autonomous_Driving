
import torch
import torch_directml

device = torch_directml.device()

print("PyTorch:", torch.__version__)
print("DirectML device:", device)

x = torch.randn(2048, 2048, device=device)
y = torch.randn(2048, 2048, device=device)

z = torch.matmul(x, y)

print("Result device:", z.device)
print("Result shape:", z.shape)
print("GPU computation successful!")
