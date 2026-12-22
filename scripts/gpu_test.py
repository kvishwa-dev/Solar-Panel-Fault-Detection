
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

    print(
        "GPU Memory:",
        round(
            torch.cuda.get_device_properties(0).total_memory / 1024**3,
            2
        ),
        "GB"
    )

    x = torch.rand(1000, 1000).cuda()
    y = torch.rand(1000, 1000).cuda()

    z = torch.matmul(x, y)

    print("Matrix multiplication successful!")
    print("Tensor device:", z.device)
else:
    print("CUDA is not available.")
