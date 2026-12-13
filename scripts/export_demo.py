# scripts/export_demo.py
import torch
from safetensors.torch import save_file

torch.manual_seed(42)
fc1 = torch.nn.Linear(16, 32)
fc2 = torch.nn.Linear(32, 3)

save_file(
    {
        "fc1.weight": fc1.weight.detach().contiguous(),
        "fc1.bias": fc1.bias.detach().contiguous(),
        "fc2.weight": fc2.weight.detach().contiguous(),
        "fc2.bias": fc2.bias.detach().contiguous(),
    },
    "demo.safetensors",
)

x = torch.full((1, 16), 0.25)
with torch.no_grad():
    y = fc2(torch.relu(fc1(x))).squeeze(0).tolist()
print("PyTorch:", " ".join(f"{v:.6f}" for v in y))
