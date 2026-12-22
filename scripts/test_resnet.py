import torch
import torchvision

print("Torch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("CUDA:", torch.cuda.is_available())

print("\n[1] Testing basic model initialization")

model = torchvision.models.resnet18(weights=None)
print("SUCCESS: ResNet18 initialized")

print("\n[2] Testing forward pass")

x = torch.randn(1, 3, 224, 224)
output = model(x)
print("Output shape:", output.shape)

print("\n[3] Testing pretrained weights")

model = torchvision.models.resnet18(
    weights=torchvision.models.ResNet18_Weights.DEFAULT
)

print("SUCCESS: Pretrained weights loaded")