
import gc
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

DEVICE = torch.device("cpu")

checkpoint = torch.load(
    "model.pth",
    map_location="cpu",
    weights_only=False
)

# Keep your existing DeepLab model construction here.
# Example:
# model = create_model(num_classes=2)

state_dict = checkpoint.get("model_state_dict", checkpoint)
model.load_state_dict(state_dict)

del checkpoint
del state_dict
gc.collect()

model.to(DEVICE)
model.eval()
