
import gc
import torch
from torchvision.models.segmentation import deeplabv3_resnet50

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

DEVICE = torch.device("cpu")

# Create the same architecture used during training
model = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=2)

checkpoint = torch.load(
    "model.pth",
    map_location="cpu",
    weights_only=False
)

state_dict = checkpoint.get("model_state_dict", checkpoint)

# Load trained weights
model.load_state_dict(state_dict)

del checkpoint
del state_dict
gc.collect()

model.to(DEVICE)
model.eval()
