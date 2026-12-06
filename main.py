
import io
import os
import uuid
from pathlib import Path

import numpy as np
import torch

from PIL import Image
from torchvision import transforms
from torchvision.models.segmentation import deeplabv3_resnet50

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse


# ---------------- CONFIG ----------------

MODEL_PATH = os.getenv("MODEL_PATH", "model.pth")
IMAGE_SIZE = 256
THRESHOLD = 0.5
MAX_UPLOAD_SIZE = 12 * 1024 * 1024
MAX_PIXELS = 8_000_000

DEVICE = torch.device("cpu")

torch.set_num_threads(1)

app = FastAPI(title="FOCUS Ultrasound AI")

RESULTS = {}


# ---------------- MODEL ----------------

model = deeplabv3_resnet50(
    weights=None,
    weights_backbone=None,
    num_classes=2,
    aux_loss=None
)

if not os.path.isfile(MODEL_PATH):
    raise RuntimeError(
        f"Checkpoint missing: {MODEL_PATH}"
    )

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

state_dict = (
    checkpoint["model_state_dict"]
    if isinstance(checkpoint, dict)
    and "model_state_dict" in checkpoint
    else checkpoint
)

model.load_state_dict(state_dict)
model.eval()


# ---------------- PREPROCESS ----------------

preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ---------------- INFERENCE ----------------

def infer(image):

    tensor = preprocess(image).unsqueeze(0)

    with torch.inference_mode():

        logits = model(tensor)["out"]

        probs = torch.sigmoid(logits)

        probs = torch.nn.functional.interpolate(
            probs,
            size=(image.height, image.width),
            mode="bilinear",
            align_corners=False
        )[0].cpu().numpy()

    cardiac = (probs[0] >= THRESHOLD).astype(np.uint8) * 255
    thorax = (probs[1] >= THRESHOLD).astype(np.uint8) * 255

    return cardiac, thorax


# ---------------- IMAGE HELPERS ----------------

def png_bytes(image):

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def mask_png(mask):

    return png_bytes(
        Image.fromarray(mask.astype(np.uint8))
    )


def overlay_image(image, cardiac, thorax):

    base = np.asarray(image.convert("RGB")).astype(np.float32)

    c = cardiac > 0
    t = thorax > 0

    colors = np.zeros_like(base)

    colors[c] = [255, 45, 75]
    colors[t] = [25, 230, 155]
    colors[c & t] = [255, 220, 40]

    active = c | t

    base[active] = (
        0.55 * base[active] +
        0.45 * colors[active]
    )

    return Image.fromarray(
        np.clip(base, 0, 255).astype(np.uint8)
    )


# ---------------- ROUTES ----------------

@app.get("/", response_class=HTMLResponse)
async def home():

    path = Path(__file__).with_name("index.html")

    if not path.exists():
        raise HTTPException(500, "index.html missing")

    return path.read_text(encoding="utf-8")


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    raw = await file.read()

    if not raw:
        raise HTTPException(400, "Empty upload")

    if len(raw) > MAX_UPLOAD_SIZE:
        raise HTTPException(413, "Maximum upload size is 12 MB")

    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        image.load()
    except Exception:
        raise HTTPException(400, "Invalid image")

    if image.width * image.height > MAX_PIXELS:
        raise HTTPException(413, "Image resolution too large")

    try:

        cardiac, thorax = infer(image)

        overlay = overlay_image(image, cardiac, thorax)

        result_id = uuid.uuid4().hex

        RESULTS.clear()

        RESULTS[result_id] = {
            "cardiac": mask_png(cardiac),
            "thorax": mask_png(thorax),
            "overlay": png_bytes(overlay)
        }

        return {
            "cardiac_url": f"/result/{result_id}/cardiac",
            "thorax_url": f"/result/{result_id}/thorax",
            "overlay_url": f"/result/{result_id}/overlay"
        }

    except Exception as exc:
        raise HTTPException(500, str(exc))


@app.get("/result/{rid}/{kind}")
async def result(rid: str, kind: str):

    if kind not in ("cardiac", "thorax", "overlay"):
        raise HTTPException(404)

    if rid not in RESULTS:
        raise HTTPException(404, "Result expired")

    return StreamingResponse(
        io.BytesIO(RESULTS[rid][kind]),
        media_type="image/png",
        headers={
            "Content-Disposition": f"inline; filename={kind}.png"
        }
    )
