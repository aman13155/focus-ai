
import io
import base64
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from torchvision.models.segmentation import deeplabv3_resnet50
import torch.nn.functional as F

PROJECT = Path(__file__).parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="FOCUS Ultrasound Segmentation")

model = deeplabv3_resnet50(
    weights=None,
    weights_backbone=None,
    num_classes=2
)

checkpoint_path = PROJECT / "model.pth"
if not checkpoint_path.exists():
    raise RuntimeError("model.pth not found")

checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

if "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.to(DEVICE)
model.eval()

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1)


def png_base64(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


@app.get("/", response_class=HTMLResponse)
def home():
    return (PROJECT / "templates" / "index.html").read_text()


@app.get("/health")
def health():
    return {"status": "ok", "device": str(DEVICE)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ["image/png", "image/jpeg", "image/jpg"]:
        raise HTTPException(400, "Upload a PNG or JPEG image.")

    contents = await file.read()
    if len(contents) > 15 * 1024 * 1024:
        raise HTTPException(413, "Image must be smaller than 15 MB.")

    try:
        original = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid image file.")

    original_size = original.size
    resized = original.resize((256,256), Image.Resampling.BILINEAR)

    arr = np.asarray(resized).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2,0,1).unsqueeze(0)
    tensor = (tensor - MEAN) / STD
    tensor = tensor.to(DEVICE)

    with torch.no_grad():
        output = model(tensor)["out"]
        output = F.interpolate(
            output, size=(original_size[1], original_size[0]),
            mode="bilinear", align_corners=False
        )
        probabilities = torch.sigmoid(output)[0].cpu().numpy()

    cardiac = (probabilities[0] >= 0.5).astype(np.uint8) * 255
    thorax  = (probabilities[1] >= 0.5).astype(np.uint8) * 255

    cardiac_img = Image.fromarray(cardiac)
    thorax_img = Image.fromarray(thorax)

    overlay = np.asarray(original).copy().astype(np.float32)

    red = cardiac > 0
    green = thorax > 0

    overlay[red] = 0.55 * overlay[red] + 0.45 * np.array([255, 40, 40])
    overlay[green] = 0.55 * overlay[green] + 0.45 * np.array([40, 255, 80])

    overlay_img = Image.fromarray(np.uint8(np.clip(overlay,0,255)))

    return {
        "original": png_base64(original),
        "overlay": png_base64(overlay_img),
        "cardiac": png_base64(cardiac_img),
        "thorax": png_base64(thorax_img)
    }
