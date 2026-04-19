"""ONE-TIME, ALREADY RAN — do not re-run unless you have a fresh upstream checkpoint.

Historical: cat-alan's model.pth was saved as a full nn.Module pickle with
reference 'models.m5.M5'. This script re-saved it as a state_dict so
pet_emotion.models.M5 can load it cleanly. The result lives at
weights/cat_m5.pt and is checked in. Kept for reproducibility.
"""
import sys
import types
import torch
import torch.nn as nn

# Create a shim matching the original class path so pickle can resolve it.
shim_pkg = types.ModuleType("models")
shim_mod = types.ModuleType("models.m5")
sys.modules["models"] = shim_pkg
sys.modules["models.m5"] = shim_mod

from pet_emotion.models import M5  # our version

shim_mod.M5 = M5

old_path = "/Users/wenbiaoli/Desktop/StarkHacks2026/cat-alan/examples/model/data/model.pth"
new_path = "weights/cat_m5.pt"

model = torch.load(old_path, map_location="cpu", weights_only=False)
print("loaded:", type(model).__name__)
print("fc shape:", model.fc.weight.shape)

filters = []
kernels = []
strides = []
for m in model.model:
    if isinstance(m, nn.Conv1d):
        filters.append(m.out_channels)
        kernels.append(m.kernel_size[0])
        strides.append(m.stride[0])

print("filters:", filters)
print("kernel_sizes:", kernels)
print("strides:", strides)

torch.save({
    "state_dict": model.state_dict(),
    "classes": [
        "Happy", "Resting", "Angry", "Paining", "Mother Call",
        "Warning", "Hunting", "Fighting", "Defence", "Mating",
    ],
    "kernel_sizes": kernels,
    "filters": filters,
    "strides": strides,
    "num_classes": model.fc.out_features,
}, new_path)
print(f"saved -> {new_path}")
